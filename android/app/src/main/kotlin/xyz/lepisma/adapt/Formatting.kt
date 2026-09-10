package xyz.lepisma.adapt

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val timestampFormat = SimpleDateFormat("MMM d, HH:mm", Locale.getDefault())

fun formatTimestamp(millis: Long): String = timestampFormat.format(Date(millis))

fun formatDuration(ms: Long): String {
    val totalSeconds = ms / 1000
    val minutes = totalSeconds / 60
    val seconds = totalSeconds % 60
    return "%d:%02d".format(minutes, seconds)
}

fun formatBytes(bytes: Long): String {
    if (bytes < 1024) return "$bytes B"
    val units = listOf("KB", "MB", "GB")
    var value = bytes / 1024.0
    var unitIndex = 0
    while (value >= 1024 && unitIndex < units.lastIndex) {
        value /= 1024.0
        unitIndex++
    }
    return "%.1f %s".format(value, units[unitIndex])
}
