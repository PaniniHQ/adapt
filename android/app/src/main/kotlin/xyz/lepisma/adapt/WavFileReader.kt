package xyz.lepisma.adapt

import java.io.File
import java.io.RandomAccessFile

/**
 * Reads back the mono 16-bit PCM WAV files [WavFileWriter] produces (a fixed
 * 44-byte header, then raw little-endian samples) — just enough for
 * re-feeding a saved recording into a transcriber, not general WAV parsing.
 */
object WavFileReader {

    private const val HEADER_SIZE = 44

    fun readMonoPcm16(file: File): ShortArray {
        RandomAccessFile(file, "r").use { raf ->
            val dataBytes = (raf.length() - HEADER_SIZE).toInt().coerceAtLeast(0)
            raf.seek(HEADER_SIZE.toLong())
            val bytes = ByteArray(dataBytes)
            raf.readFully(bytes)
            val samples = ShortArray(dataBytes / 2)
            for (i in samples.indices) {
                val lo = bytes[i * 2].toInt() and 0xFF
                val hi = bytes[i * 2 + 1].toInt()
                samples[i] = ((hi shl 8) or lo).toShort()
            }
            return samples
        }
    }
}
