package xyz.lepisma.adapt

import android.content.Context
import java.io.File

/**
 * Persists finished sessions as plain folders under the app's private storage:
 * `sessions/<id>/audio.wav`, `transcript.txt`, and `meta.properties`. No
 * database needed for a handful of demo recordings.
 */
class SessionRepository(context: Context) {

    private val root: File = File(context.filesDir, "sessions").apply { mkdirs() }

    fun newAudioTarget(id: String): File {
        val dir = File(root, id).apply { mkdirs() }
        return File(dir, "audio.wav")
    }

    fun save(
        id: String,
        startedAtMillis: Long,
        durationMs: Long,
        transcript: String,
        audioFile: File,
        modelName: String = "",
    ): Session {
        val dir = File(root, id).apply { mkdirs() }
        File(dir, "transcript.txt").writeText(transcript)
        File(dir, "meta.properties").writeText(
            "startedAtMillis=$startedAtMillis\ndurationMs=$durationMs\nmodelName=$modelName\n"
        )
        return Session(id, startedAtMillis, durationMs, transcript, audioFile, modelName)
    }

    fun list(): List<Session> {
        val dirs = root.listFiles { f -> f.isDirectory } ?: emptyArray()
        return dirs.mapNotNull(::readSession).sortedByDescending { it.startedAtMillis }
    }

    fun delete(session: Session) {
        session.audioFile.parentFile?.deleteRecursively()
    }

    private fun readSession(dir: File): Session? {
        val audio = File(dir, "audio.wav")
        val transcriptFile = File(dir, "transcript.txt")
        val metaFile = File(dir, "meta.properties")
        if (!audio.exists() || !transcriptFile.exists() || !metaFile.exists()) return null

        val meta = metaFile.readLines().mapNotNull { line ->
            val parts = line.split("=", limit = 2)
            if (parts.size == 2) parts[0] to parts[1] else null
        }.toMap()

        val startedAt = meta["startedAtMillis"]?.toLongOrNull() ?: return null
        val duration = meta["durationMs"]?.toLongOrNull() ?: 0L
        val modelName = meta["modelName"] ?: ""
        return Session(dir.name, startedAt, duration, transcriptFile.readText(), audio, modelName)
    }
}
