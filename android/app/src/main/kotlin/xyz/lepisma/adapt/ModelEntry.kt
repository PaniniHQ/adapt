package xyz.lepisma.adapt

import java.io.File

/** A named, on-device Moonshine streaming model directory. */
data class ModelEntry(
    val id: String,
    val name: String,
    val arch: Int,
    val dir: File,
)
