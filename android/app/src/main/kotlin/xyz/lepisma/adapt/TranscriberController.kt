package xyz.lepisma.adapt

import ai.moonshine.voice.Transcriber
import ai.moonshine.voice.TranscriptEvent
import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.UUID

/** Where the loaded model stands, so the UI can show the right screen. */
sealed interface ModelState {
    data object Loading : ModelState
    data object Missing : ModelState
    data class Downloading(val progress: Float) : ModelState
    data class Error(val message: String) : ModelState
    data object Ready : ModelState
}

/**
 * Owns the Moonshine transcriber, the model library, the microphone capture
 * loop, and turning a recording session into a saved [Session]. One instance
 * lives for the whole app (see [MainActivity]) since loading a model is the
 * expensive part.
 *
 * Models are user-managed (see [ModelRepository]/[ModelsScreen]) rather than
 * hardcoded to one export: a fine-tune from this repo's training scripts
 * (see ../README.org) gets imported by name and can be switched between at
 * runtime.
 */
class TranscriberController(context: Context) {

    private val appContext = context.applicationContext
    private val sessions = SessionRepository(appContext)
    val modelRepository = ModelRepository(appContext)
    private val transcriber = Transcriber()
    private val mainHandler = Handler(Looper.getMainLooper())

    var modelState by mutableStateOf<ModelState>(ModelState.Loading)
        private set
    var activeModel by mutableStateOf<ModelEntry?>(null)
        private set
    var availableModels by mutableStateOf<List<ModelEntry>>(emptyList())
        private set

    var isRecording by mutableStateOf(false)
        private set
    var partialText by mutableStateOf("")
        private set
    var recordingElapsedMs by mutableStateOf(0L)
        private set
    val finalizedLines = mutableStateListOf<String>()

    // Second, independent Transcriber for live side-by-side comparison (see
    // ModelReplayer, which already established that this binding supports
    // more than one instance at once). Off by default: running two models on
    // one audio stream, one addAudio() call after the other on the capture
    // thread, is strictly slower than a single model and not representative
    // of normal transcription latency -- the UI gates this behind an
    // explicit switch and a warning, never the default path.
    private val compareTranscriber = Transcriber()

    var compareEnabled by mutableStateOf(false)
        private set
    var compareModel by mutableStateOf<ModelEntry?>(null)
        private set
    var compareModelState by mutableStateOf<ModelState>(ModelState.Missing)
        private set
    var comparePartialText by mutableStateOf("")
        private set
    val compareFinalizedLines = mutableStateListOf<String>()

    @Volatile private var captureThread: Thread? = null
    @Volatile private var stopRequested = false

    // Mutated synchronously on the capture thread as transcript events arrive
    // (Transcriber's listener callbacks run on whichever thread called
    // addAudio()/stop()). These are the source of truth for the saved
    // transcript; the Compose state above is just a mirror for the UI, kept
    // in sync via postMain so a read from the capture thread never races a
    // pending UI update.
    private val linesInternal = mutableListOf<String>()
    private var partialInternal = ""
    private val compareLinesInternal = mutableListOf<String>()
    private var comparePartialInternal = ""
    private var onSessionSaved: ((Session) -> Unit)? = null

    init {
        transcriber.addListener { event -> onTranscriptEvent(event) }
        compareTranscriber.addListener { event -> onCompareTranscriptEvent(event) }
    }

    /**
     * Scans the model library and loads the active (or first available) one.
     * On a genuinely first run with no models at all, kicks off a one-time
     * automatic download of Moonshine's stock model so there's something to
     * test with immediately — deleting it afterwards won't trigger another
     * automatic download (see [ModelRepository.hasSeededDefault]). Safe to
     * call once at startup.
     */
    fun initialize() {
        Thread({
            val models = modelRepository.list()
            postMain { availableModels = models }
            val toLoad = models.find { it.id == modelRepository.activeModelId() } ?: models.firstOrNull()
            when {
                toLoad != null -> {
                    postMain { modelState = ModelState.Loading }
                    loadModelBlocking(toLoad)
                }
                !modelRepository.hasSeededDefault() -> {
                    modelRepository.markSeeded()
                    downloadDefaultModelBlocking()
                }
                else -> postMain { modelState = ModelState.Missing }
            }
        }, "adapt-model-init").start()
    }

    /**
     * Downloads Moonshine's stock model as a quick-start default. Safe to
     * call from the main thread (e.g. a "download stock model" retry
     * button) — it does its own backgrounding.
     */
    fun downloadDefaultModel() {
        Thread({ downloadDefaultModelBlocking() }, "adapt-model-download").start()
    }

    private fun downloadDefaultModelBlocking() {
        postMain { modelState = ModelState.Downloading(0f) }
        val result = modelRepository.downloadDefault(
            language = ModelRepository.DEFAULT_DOWNLOAD_LANGUAGE,
            arch = ModelRepository.DEFAULT_DOWNLOAD_ARCH,
            name = ModelRepository.DEFAULT_DOWNLOAD_NAME,
            onProgress = { fraction -> postMain { modelState = ModelState.Downloading(fraction) } },
        )
        val models = modelRepository.list()
        postMain { availableModels = models }
        result.fold(
            onSuccess = { entry -> loadModelBlocking(entry) },
            onFailure = { e -> postMain { modelState = ModelState.Error(e.message ?: "couldn't download the default model") } },
        )
    }

    /** Re-scans the model library on disk, e.g. after an `adb push` into a new folder while the app is running. */
    fun rescanModels() {
        Thread({
            val models = modelRepository.list()
            postMain { availableModels = models }
        }, "adapt-model-rescan").start()
    }

    /** Switches the active model, reloading the transcriber. No-op while recording. */
    fun switchModel(id: String) {
        if (isRecording || modelState == ModelState.Loading) return
        val entry = availableModels.find { it.id == id } ?: return
        if (entry.id == activeModel?.id && modelState == ModelState.Ready) return
        modelState = ModelState.Loading
        Thread({ loadModelBlocking(entry) }, "adapt-model-switch").start()
    }

    /** Imports a model from a user-picked folder (see [ModelRepository.importFromTree]). Runs off the main thread. */
    fun importModel(treeUri: Uri, name: String, arch: Int, onResult: (Result<ModelEntry>) -> Unit) {
        Thread({
            val result = modelRepository.importFromTree(treeUri, name, arch)
            val models = modelRepository.list()
            postMain { availableModels = models }
            val imported = result.getOrNull()
            if (imported != null && activeModel == null) {
                postMain { modelState = ModelState.Loading }
                loadModelBlocking(imported)
            }
            postMain { onResult(result) }
        }, "adapt-model-import").start()
    }

    fun renameModel(id: String, newName: String) {
        modelRepository.rename(id, newName)
        availableModels = modelRepository.list()
        if (activeModel?.id == id) {
            activeModel = availableModels.find { it.id == id }
        }
    }

    /** No-op while recording, so the active model can't be pulled out from under a capture in progress. */
    fun deleteModel(id: String) {
        if (isRecording) return
        val entry = availableModels.find { it.id == id } ?: return
        val wasActive = activeModel?.id == id
        val wasCompare = compareModel?.id == id
        modelRepository.delete(entry)
        availableModels = modelRepository.list()
        if (wasActive) {
            activeModel = null
            val next = availableModels.firstOrNull()
            if (next != null) {
                modelState = ModelState.Loading
                Thread({ loadModelBlocking(next) }, "adapt-model-switch").start()
            } else {
                modelState = ModelState.Missing
            }
        }
        if (wasCompare) {
            if (compareTranscriber.isLoaded) compareTranscriber.close()
            compareModel = null
            compareModelState = ModelState.Missing
        }
    }

    /**
     * Turns live two-model comparison on/off (see [pickCompareModel]). No-op
     * while recording. Turning it off releases the second model so it isn't
     * sitting loaded in memory for no reason.
     */
    fun enableCompare(enabled: Boolean) {
        if (isRecording || enabled == compareEnabled) return
        if (!enabled) {
            if (compareTranscriber.isLoaded) compareTranscriber.close()
            compareModel = null
            compareModelState = ModelState.Missing
        }
        compareEnabled = enabled
    }

    /**
     * Loads [entry] into the second transcriber used for live comparison.
     * Independent of the main [activeModel]/[switchModel] so comparing
     * doesn't disturb normal single-model use. No-op while recording.
     */
    fun pickCompareModel(entry: ModelEntry) {
        if (isRecording) return
        if (entry.id == compareModel?.id && compareModelState == ModelState.Ready) return
        compareModelState = ModelState.Loading
        Thread({
            try {
                if (compareTranscriber.isLoaded) compareTranscriber.close()
                compareTranscriber.loadFromFiles(entry.dir.absolutePath, entry.arch)
                postMain {
                    compareModel = entry
                    compareModelState = ModelState.Ready
                }
            } catch (e: Exception) {
                postMain { compareModelState = ModelState.Error(e.message ?: "failed to load model") }
            }
        }, "adapt-compare-model-load").start()
    }

    /** Loads [entry] into the shared transcriber and posts the resulting state. Blocking; call off the main thread. */
    private fun loadModelBlocking(entry: ModelEntry) {
        try {
            if (transcriber.isLoaded) transcriber.close()
            transcriber.loadFromFiles(entry.dir.absolutePath, entry.arch)
            modelRepository.setActiveModelId(entry.id)
            postMain {
                activeModel = entry
                modelState = ModelState.Ready
            }
        } catch (e: Exception) {
            postMain { modelState = ModelState.Error(e.message ?: "failed to load model") }
        }
    }

    fun listSessions(): List<Session> = sessions.list()

    fun deleteSession(session: Session) = sessions.delete(session)

    fun startRecording() {
        if (isRecording || modelState != ModelState.Ready) return
        isRecording = true
        partialText = ""
        finalizedLines.clear()
        linesInternal.clear()
        partialInternal = ""
        comparePartialText = ""
        compareFinalizedLines.clear()
        compareLinesInternal.clear()
        comparePartialInternal = ""
        recordingElapsedMs = 0L
        stopRequested = false

        val sessionId = UUID.randomUUID().toString()
        val startedAt = System.currentTimeMillis()
        val audioFile = sessions.newAudioTarget(sessionId)
        val modelName = activeModel?.name ?: ""

        val thread = Thread({ captureLoop(sessionId, startedAt, audioFile, modelName) }, "adapt-mic-capture")
        captureThread = thread
        thread.start()
    }

    /** Signals the capture loop to wind down; it saves the session and reports back on the main thread. */
    fun stopRecording(onSaved: (Session) -> Unit) {
        if (!isRecording) return
        stopRequested = true
        onSessionSaved = onSaved
    }

    fun release() {
        stopRequested = true
        captureThread?.join(500)
        transcriber.close()
        if (compareTranscriber.isLoaded) compareTranscriber.close()
    }

    @SuppressLint("MissingPermission") // caller (MainActivity) checks RECORD_AUDIO before calling startRecording()
    private fun captureLoop(sessionId: String, startedAt: Long, audioFile: File, modelName: String) {
        val minBuffer = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val bufferSize = maxOf(minBuffer, CHUNK_SAMPLES * 4)
        val audioRecord = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize,
        )
        val wav = WavFileWriter(audioFile, SAMPLE_RATE)
        val shortBuffer = ShortArray(CHUNK_SAMPLES)
        val floatBuffer = FloatArray(CHUNK_SAMPLES)
        var samplesCaptured = 0L
        // Frozen for the whole recording: toggling compare mode is disabled
        // while isRecording anyway, so this can't change mid-capture.
        val useCompare = compareEnabled && compareTranscriber.isLoaded

        try {
            audioRecord.startRecording()
            transcriber.start()
            if (useCompare) compareTranscriber.start()

            while (!stopRequested) {
                val read = audioRecord.read(shortBuffer, 0, shortBuffer.size)
                if (read <= 0) continue
                wav.write(shortBuffer, read)
                for (i in 0 until read) {
                    floatBuffer[i] = shortBuffer[i] / 32768f
                }
                transcriber.addAudio(floatBuffer.copyOf(read), SAMPLE_RATE)
                // Sequential, on purpose: running a second model's inference
                // here is what makes comparison mode slower than normal
                // capture (see the warning shown next to its toggle) -- it's
                // never on by default.
                if (useCompare) compareTranscriber.addAudio(floatBuffer.copyOf(read), SAMPLE_RATE)
                samplesCaptured += read
                val elapsed = samplesCaptured * 1000 / SAMPLE_RATE
                postMain { recordingElapsedMs = elapsed }
            }

            transcriber.stop()
            if (useCompare) compareTranscriber.stop()
        } finally {
            audioRecord.stop()
            audioRecord.release()
            wav.finish()
        }

        val transcript = (linesInternal + partialInternal).filter { it.isNotBlank() }.joinToString("\n")
        val durationMs = samplesCaptured * 1000 / SAMPLE_RATE
        val session = sessions.save(sessionId, startedAt, durationMs, transcript, audioFile, modelName)

        postMain {
            isRecording = false
            // Leave partialText/finalizedLines as they are: this is the record
            // screen's only view of what was just said, and it stays visible
            // (nothing here navigates away) until the next startRecording()
            // clears it.
            onSessionSaved?.invoke(session)
            onSessionSaved = null
        }
    }

    private fun onTranscriptEvent(event: TranscriptEvent) {
        when (event) {
            is TranscriptEvent.LineTextChanged -> {
                if (!event.line.isComplete) {
                    partialInternal = event.line.text ?: ""
                    postMain { partialText = partialInternal }
                }
            }
            is TranscriptEvent.LineCompleted -> {
                val text = event.line.text?.trim().orEmpty()
                if (text.isNotEmpty()) {
                    linesInternal.add(text)
                }
                partialInternal = ""
                postMain {
                    if (text.isNotEmpty()) finalizedLines.add(text)
                    partialText = ""
                }
            }
            else -> Unit
        }
    }

    private fun onCompareTranscriptEvent(event: TranscriptEvent) {
        when (event) {
            is TranscriptEvent.LineTextChanged -> {
                if (!event.line.isComplete) {
                    comparePartialInternal = event.line.text ?: ""
                    postMain { comparePartialText = comparePartialInternal }
                }
            }
            is TranscriptEvent.LineCompleted -> {
                val text = event.line.text?.trim().orEmpty()
                if (text.isNotEmpty()) {
                    compareLinesInternal.add(text)
                }
                comparePartialInternal = ""
                postMain {
                    if (text.isNotEmpty()) compareFinalizedLines.add(text)
                    comparePartialText = ""
                }
            }
            else -> Unit
        }
    }

    private fun postMain(action: () -> Unit) {
        mainHandler.post(action)
    }

    companion object {
        private const val SAMPLE_RATE = 16000
        private const val CHUNK_SAMPLES = 1600 // 100ms at 16kHz
    }
}
