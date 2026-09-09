package xyz.lepisma.adapt

import ai.moonshine.voice.JNI
import ai.moonshine.voice.Transcriber
import ai.moonshine.voice.TranscriberOption
import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.documentfile.provider.DocumentFile
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

/**
 * Manages the on-device library of named Moonshine streaming models: where
 * their files live, what the user called them, which one is active, and
 * importing a new one from a folder the user picks (Storage Access
 * Framework), since fine-tunes come from outside the app.
 *
 * Model directories live under the app's external files dir (same place the
 * single-model layout used before lived), each named by a random id:
 * `models/<id>/{frontend,encoder,adapter,cross_kv,decoder_kv}.ort`,
 * `streaming_config.json`, `tokenizer.bin`. Display name and architecture are
 * kept in SharedPreferences rather than on disk, so renaming is instant and
 * doesn't touch files a user may also be managing over adb.
 */
class ModelRepository(context: Context) {

    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences("adapt_models", Context.MODE_PRIVATE)

    val modelsRoot: File = (appContext.getExternalFilesDir(null) ?: appContext.filesDir)
        .resolve("models")
        .apply { mkdirs() }

    /** Every subdirectory that has a complete set of required model files. */
    fun list(): List<ModelEntry> {
        val dirs = modelsRoot.listFiles { f -> f.isDirectory } ?: emptyArray()
        return dirs
            .filter { dir -> hasRequiredFiles(dir) }
            .map { dir -> entryFor(dir.name, dir) }
            .sortedBy { it.name.lowercase() }
    }

    fun activeModelId(): String? = prefs.getString(KEY_ACTIVE_MODEL, null)

    fun setActiveModelId(id: String) {
        prefs.edit().putString(KEY_ACTIVE_MODEL, id).apply()
    }

    fun rename(id: String, newName: String) {
        prefs.edit().putString(nameKey(id), newName).apply()
    }

    fun delete(entry: ModelEntry) {
        entry.dir.deleteRecursively()
        prefs.edit().remove(nameKey(entry.id)).remove(archKey(entry.id)).apply()
        if (activeModelId() == entry.id) {
            prefs.edit().remove(KEY_ACTIVE_MODEL).apply()
        }
    }

    /**
     * Copies the required files out of a user-picked folder (from
     * `OpenDocumentTree`) into a new model directory. Blocking; call off the
     * main thread.
     */
    fun importFromTree(treeUri: Uri, name: String, arch: Int): Result<ModelEntry> {
        val root = DocumentFile.fromTreeUri(appContext, treeUri)
            ?: return Result.failure(IllegalArgumentException("Couldn't open the picked folder"))

        val fixedFiles = FIXED_REQUIRED_FILES.associateWith { root.findFile(it) }
        val missingFixed = fixedFiles.filterValues { it == null || !it.exists() }.keys

        val frontendFiles = frontendFilesIn { filename -> root.findFile(filename)?.takeIf { it.exists() } }
        val missing = if (frontendFiles.isEmpty()) missingFixed + FRONTEND_LABEL else missingFixed
        if (missing.isNotEmpty()) {
            return Result.failure(IllegalArgumentException("Missing files: ${missing.joinToString(", ")}"))
        }

        val sourceFiles = fixedFiles + frontendFiles
        val id = UUID.randomUUID().toString().take(8)
        val dir = File(modelsRoot, id).apply { mkdirs() }
        try {
            for ((filename, doc) in sourceFiles) {
                val input = appContext.contentResolver.openInputStream(doc!!.uri)
                    ?: throw IllegalStateException("Couldn't read $filename")
                input.use { stream -> File(dir, filename).outputStream().use { out -> stream.copyTo(out) } }
            }
        } catch (e: Exception) {
            dir.deleteRecursively()
            return Result.failure(e)
        }

        prefs.edit()
            .putString(nameKey(id), name)
            .putInt(archKey(id), arch)
            .apply()

        return Result.success(entryFor(id, dir))
    }

    fun hasSeededDefault(): Boolean = prefs.getBoolean(KEY_SEEDED_DEFAULT, false)

    fun markSeeded() {
        prefs.edit().putBoolean(KEY_SEEDED_DEFAULT, true).apply()
    }

    /**
     * Downloads Moonshine's own published stock model from its official
     * catalog (not one of this repo's fine-tunes) — a quick-start default so
     * there's something to test with right after install. Blocking; call
     * off the main thread. [onProgress] is called with a 0..1 fraction,
     * from whichever thread the download happens to be on at the time.
     */
    fun downloadDefault(
        language: String,
        arch: Int,
        name: String,
        onProgress: (Float) -> Unit,
    ): Result<ModelEntry> {
        return try {
            val manifestJson = Transcriber.getSttDependencies(
                language,
                listOf(TranscriberOption("model_arch", arch.toString())),
            )
            val downloads = parseManifest(manifestJson)
            Log.i(TAG, "Catalog for $language/$arch listed ${downloads.size} files: " +
                downloads.joinToString { "${it.name} (${it.size}B)" })
            if (downloads.isEmpty()) {
                return Result.failure(IllegalStateException("The catalog listed no files for this model"))
            }

            val id = UUID.randomUUID().toString().take(8)
            val dir = File(modelsRoot, id).apply { mkdirs() }
            try {
                downloads.forEachIndexed { index, file ->
                    downloadFileWithRetry(file, File(dir, file.name)) { fileFraction ->
                        onProgress((index + fileFraction) / downloads.size)
                    }
                    Log.i(TAG, "Downloaded ${file.name}: ${File(dir, file.name).length()}B")
                }
            } catch (e: Exception) {
                Log.w(TAG, "Giving up on this model download", e)
                dir.deleteRecursively()
                return Result.failure(e)
            }

            val missingFixed = FIXED_REQUIRED_FILES.filterNot { File(dir, it).isFile }
            val hasFrontend = frontendFilesIn { filename -> File(dir, filename).takeIf { it.isFile } }.isNotEmpty()
            val missing = if (hasFrontend) missingFixed else missingFixed + FRONTEND_LABEL
            if (missing.isNotEmpty()) {
                // The catalog itself didn't list one of the files we need (as opposed to a
                // download of a listed file failing, which throws above instead) — log what
                // it did list so that's diagnosable from logcat.
                Log.w(TAG, "Catalog never listed: $missing. It listed: ${downloads.map { it.name }}")
                dir.deleteRecursively()
                return Result.failure(IllegalStateException("Download incomplete, missing: ${missing.joinToString(", ")}"))
            }

            prefs.edit().putString(nameKey(id), name).putInt(archKey(id), arch).apply()
            Result.success(entryFor(id, dir))
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private data class ManifestFile(val url: String, val name: String, val size: Long)

    /**
     * Parses the manifest into per-file download descriptors. Real shape
     * (confirmed against the native `moonshine_get_stt_dependencies` output,
     * not just the header comment on the Java binding, which undersells it):
     * `{"groups":[{"base_url":"...","files":[{"name":"a","url":"https://...","size":123,...}]}]}`
     * — each file already carries its own absolute `url`, so there's no
     * `base_url` joining to get right (or wrong). `size` is the authoritative
     * byte count, used to catch a connection that dropped mid-download
     * without throwing (see [downloadFileWithRetry]).
     */
    private fun parseManifest(manifestJson: String): List<ManifestFile> {
        val manifest = JSONObject(manifestJson)
        val groups = manifest.getJSONArray("groups")
        val downloads = mutableListOf<ManifestFile>()
        for (i in 0 until groups.length()) {
            val group = groups.getJSONObject(i)
            val files = group.getJSONArray("files")
            for (j in 0 until files.length()) {
                val file = files.getJSONObject(j)
                downloads += ManifestFile(
                    url = file.getString("url"),
                    name = file.getString("name"),
                    size = file.optLong("size", -1L),
                )
            }
        }
        return downloads
    }

    /**
     * Downloads one file, retrying a couple of times on failure — a mobile
     * connection dropping mid-transfer for one of several dozen-MB files is
     * common enough to be worth riding out rather than failing the whole
     * model over.
     */
    private fun downloadFileWithRetry(file: ManifestFile, target: File, onProgress: (Float) -> Unit) {
        var lastError: Exception? = null
        repeat(DOWNLOAD_ATTEMPTS) { attempt ->
            try {
                downloadFile(file, target, onProgress)
                return
            } catch (e: Exception) {
                Log.w(TAG, "Attempt ${attempt + 1}/$DOWNLOAD_ATTEMPTS failed for ${file.name}", e)
                lastError = e
                target.delete()
                if (attempt < DOWNLOAD_ATTEMPTS - 1) {
                    Thread.sleep(1000L * (attempt + 1))
                }
            }
        }
        throw lastError ?: IOException("Failed to download ${file.name}")
    }

    private fun downloadFile(file: ManifestFile, target: File, onProgress: (Float) -> Unit) {
        val connection = URL(file.url).openConnection() as HttpURLConnection
        connection.connectTimeout = 15_000
        connection.readTimeout = 15_000
        try {
            connection.connect()
            if (connection.responseCode !in 200..299) {
                throw IOException("HTTP ${connection.responseCode} for ${file.url}")
            }
            // The manifest's own size is authoritative for completeness; the
            // header is only a hint for progress reporting and can be absent
            // (e.g. chunked transfer encoding).
            val expected = if (file.size > 0) file.size else connection.contentLengthLong
            connection.inputStream.use { input ->
                target.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var readSoFar = 0L
                    while (true) {
                        val read = input.read(buffer)
                        if (read < 0) break
                        output.write(buffer, 0, read)
                        readSoFar += read
                        if (expected > 0) onProgress(readSoFar.toFloat() / expected)
                    }
                    if (expected > 0 && readSoFar != expected) {
                        throw IOException("${file.name}: got $readSoFar of $expected bytes (connection likely dropped)")
                    }
                }
            }
        } finally {
            connection.disconnect()
        }
    }

    private fun hasRequiredFiles(dir: File): Boolean {
        if (!FIXED_REQUIRED_FILES.all { File(dir, it).isFile }) return false
        return frontendFilesIn { filename -> File(dir, filename).takeIf { it.isFile } }.isNotEmpty()
    }

    /**
     * Resolves whichever frontend shape [lookup] can find: a single
     * `frontend.ort` (what this repo's own `moonshine_voice.lora.export`
     * still produces), or the `frontend.model.ort` + `frontend.weights.ort`
     * split the moonshine.ai catalog now publishes its stock models as. The
     * native loader accepts either — confirmed by reading
     * `moonshine-streaming-model.cpp`, which checks for the split pair first
     * and falls back to a single `frontend.ort` "for pins published before
     * the split." Empty if neither shape is fully present.
     */
    private fun <T> frontendFilesIn(lookup: (String) -> T?): Map<String, T> {
        val model = lookup("frontend.model.ort")
        val weights = lookup("frontend.weights.ort")
        if (model != null && weights != null) {
            return mapOf("frontend.model.ort" to model, "frontend.weights.ort" to weights)
        }
        val single = lookup("frontend.ort")
        return if (single != null) mapOf("frontend.ort" to single) else emptyMap()
    }

    private fun entryFor(id: String, dir: File) = ModelEntry(
        id = id,
        name = prefs.getString(nameKey(id), id) ?: id,
        arch = prefs.getInt(archKey(id), DEFAULT_ARCH),
        dir = dir,
    )

    private fun nameKey(id: String) = "name_$id"
    private fun archKey(id: String) = "arch_$id"

    companion object {
        private const val TAG = "AdaptModels"
        private const val KEY_ACTIVE_MODEL = "active_model_id"
        private const val KEY_SEEDED_DEFAULT = "seeded_default_model"
        private const val DOWNLOAD_ATTEMPTS = 3
        val DEFAULT_ARCH = JNI.MOONSHINE_MODEL_ARCH_MEDIUM_STREAMING

        /** The stock model auto-downloaded on first run, before the user adds their own fine-tunes. */
        const val DEFAULT_DOWNLOAD_LANGUAGE = "en"
        val DEFAULT_DOWNLOAD_ARCH = JNI.MOONSHINE_MODEL_ARCH_TINY_STREAMING
        const val DEFAULT_DOWNLOAD_NAME = "Moonshine tiny (stock)"

        private const val FRONTEND_LABEL = "frontend.ort (or frontend.model.ort + frontend.weights.ort)"

        /**
         * Filenames every streaming Moonshine export needs besides the
         * frontend graph, which comes in either of two shapes handled
         * separately (see [frontendFilesIn]).
         */
        val FIXED_REQUIRED_FILES = listOf(
            "encoder.ort",
            "adapter.ort",
            "cross_kv.ort",
            "decoder_kv.ort",
            "streaming_config.json",
            "tokenizer.bin",
        )

        /** For display only, e.g. the "what do I need" hint on the no-models screen. */
        val DISPLAY_REQUIRED_FILES: List<String> = FIXED_REQUIRED_FILES + FRONTEND_LABEL

        /** Streaming architectures a user can pick when naming a model; the export files are the same for all four. */
        val STREAMING_ARCHS: List<Pair<String, Int>> = listOf(
            "Tiny" to JNI.MOONSHINE_MODEL_ARCH_TINY_STREAMING,
            "Base" to JNI.MOONSHINE_MODEL_ARCH_BASE_STREAMING,
            "Small" to JNI.MOONSHINE_MODEL_ARCH_SMALL_STREAMING,
            "Medium" to JNI.MOONSHINE_MODEL_ARCH_MEDIUM_STREAMING,
        )

        fun archLabel(arch: Int): String = STREAMING_ARCHS.firstOrNull { it.second == arch }?.first ?: "Unknown"
    }
}
