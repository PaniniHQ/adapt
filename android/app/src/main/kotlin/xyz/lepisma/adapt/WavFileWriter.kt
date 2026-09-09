package xyz.lepisma.adapt

import java.io.File
import java.io.RandomAccessFile

/**
 * Minimal mono 16-bit PCM WAV writer: a 44-byte placeholder header up front,
 * raw little-endian samples streamed in as they're captured, then the header
 * sizes get patched in on [finish].
 */
class WavFileWriter(file: File, private val sampleRate: Int = 16000) {

    private val raf = RandomAccessFile(file, "rw").apply {
        setLength(0)
        write(ByteArray(HEADER_SIZE))
    }
    private var dataBytesWritten = 0L

    fun write(samples: ShortArray, length: Int) {
        val bytes = ByteArray(length * 2)
        for (i in 0 until length) {
            val s = samples[i].toInt()
            bytes[i * 2] = (s and 0xFF).toByte()
            bytes[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
        }
        raf.write(bytes)
        dataBytesWritten += bytes.size
    }

    fun finish() {
        val byteRate = sampleRate * CHANNELS * BITS_PER_SAMPLE / 8
        val blockAlign = CHANNELS * BITS_PER_SAMPLE / 8
        val header = ByteArray(HEADER_SIZE)

        fun put4(offset: Int, tag: String) = tag.forEachIndexed { i, c -> header[offset + i] = c.code.toByte() }
        fun putLE32(offset: Int, value: Long) {
            header[offset] = (value and 0xFF).toByte()
            header[offset + 1] = ((value shr 8) and 0xFF).toByte()
            header[offset + 2] = ((value shr 16) and 0xFF).toByte()
            header[offset + 3] = ((value shr 24) and 0xFF).toByte()
        }
        fun putLE16(offset: Int, value: Int) {
            header[offset] = (value and 0xFF).toByte()
            header[offset + 1] = ((value shr 8) and 0xFF).toByte()
        }

        put4(0, "RIFF")
        putLE32(4, 36 + dataBytesWritten)
        put4(8, "WAVE")
        put4(12, "fmt ")
        putLE32(16, 16)
        putLE16(20, 1) // PCM
        putLE16(22, CHANNELS)
        putLE32(24, sampleRate.toLong())
        putLE32(28, byteRate.toLong())
        putLE16(32, blockAlign)
        putLE16(34, BITS_PER_SAMPLE)
        put4(36, "data")
        putLE32(40, dataBytesWritten)

        raf.seek(0)
        raf.write(header)
        raf.close()
    }

    companion object {
        private const val HEADER_SIZE = 44
        private const val CHANNELS = 1
        private const val BITS_PER_SAMPLE = 16
    }
}
