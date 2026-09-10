package xyz.lepisma.adapt

import java.io.File

/** One recorded-and-transcribed session, kept as a folder on disk. */
data class Session(
    val id: String,
    val startedAtMillis: Long,
    val durationMs: Long,
    val transcript: String,
    val audioFile: File,
    /** Display name of the model active when this was recorded, so a later
     *  "try another model" comparison has something to compare against.
     *  Blank for sessions saved before this was tracked. */
    val modelName: String = "",
)
