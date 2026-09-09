package xyz.lepisma.adapt

import ai.moonshine.voice.Transcriber
import ai.moonshine.voice.TranscriptEvent
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File

sealed interface ReplayState {
    data object Idle : ReplayState
    data object Running : ReplayState
    data object Done : ReplayState
    data class Error(val message: String) : ReplayState
}

/**
 * Re-runs a saved recording's audio through a chosen model, one chunk at a
 * time through the same streaming start()/addAudio()/stop() path a live mic
 * session uses — not [Transcriber.transcribeWithoutStreaming] — so a past
 * recording can be judged the way it would actually sound live with a
 * different fine-tune. Paced to roughly the original capture rate so the
 * partial transcript fills in as if it were live.
 *
 * Owns a transcriber independent of [TranscriberController]'s, so replaying
 * with model B doesn't disturb the app's active model A. One-shot: create,
 * [start] once, [release] when the screen goes away.
 */
class ModelReplayer {

    private val transcriber = Transcriber()
    private val mainHandler = Handler(Looper.getMainLooper())

    var state by mutableStateOf<ReplayState>(ReplayState.Idle)
        private set
    var partialText by mutableStateOf("")
        private set
    val finalizedLines = mutableStateListOf<String>()

    @Volatile private var cancelRequested = false
    private var thread: Thread? = null

    init {
        transcriber.addListener { event -> onTranscriptEvent(event) }
    }

    fun start(model: ModelEntry, audioFile: File) {
        if (state == ReplayState.Running) return
        cancelRequested = false
        finalizedLines.clear()
        partialText = ""
        state = ReplayState.Running

        thread = Thread({
            try {
                transcriber.loadFromFiles(model.dir.absolutePath, model.arch)
                val samples = WavFileReader.readMonoPcm16(audioFile)
                transcriber.start()

                var offset = 0
                val chunk = FloatArray(CHUNK_SAMPLES)
                while (offset < samples.size && !cancelRequested) {
                    val length = minOf(CHUNK_SAMPLES, samples.size - offset)
                    for (i in 0 until length) {
                        chunk[i] = samples[offset + i] / 32768f
                    }
                    transcriber.addAudio(chunk.copyOf(length), SAMPLE_RATE)
                    offset += length
                    Thread.sleep(CHUNK_MS)
                }
                transcriber.stop()
                postMain { if (state == ReplayState.Running) state = ReplayState.Done }
            } catch (e: Exception) {
                postMain { state = ReplayState.Error(e.message ?: "replay failed") }
            } finally {
                if (transcriber.isLoaded) transcriber.close()
            }
        }, "adapt-replay").apply { start() }
    }

    fun cancel() {
        cancelRequested = true
    }

    fun release() {
        cancelRequested = true
        thread?.join(500)
    }

    private fun onTranscriptEvent(event: TranscriptEvent) {
        when (event) {
            is TranscriptEvent.LineTextChanged -> {
                if (!event.line.isComplete) {
                    postMain { partialText = event.line.text ?: "" }
                }
            }
            is TranscriptEvent.LineCompleted -> {
                val text = event.line.text?.trim().orEmpty()
                postMain {
                    if (text.isNotEmpty()) finalizedLines.add(text)
                    partialText = ""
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
        private const val CHUNK_MS = 100L
    }
}
