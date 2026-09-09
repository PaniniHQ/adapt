package xyz.lepisma.adapt

import java.io.File

/** One recorded-and-transcribed session, kept as a folder on disk. */
data class Session(
    val id: String,
    val startedAtMillis: Long,
    val durationMs: Long,
    val transcript: String,
    val audioFile: File,
)
