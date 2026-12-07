package com.fluidspeech.demo

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Exact, streaming 16 kHz mono PCM16 path for card fixtures and compatible recordings. */
class PcmWav private constructor(private val source: DataInputStream, private var left: Long) : Samples {
    private val bytes = ByteArray(32768)
    override fun close() = source.close()
    override fun read(destination: FloatArray): Int {
        val n = minOf(left / 2, destination.size.toLong()).toInt()
        var offset = 0
        while (offset < n) {
            val count = minOf(bytes.size / 2, n - offset)
            source.readFully(bytes, 0, count * 2)
            for (i in 0 until count) destination[offset + i] =
                ((bytes[2*i].toInt() and 255) or (bytes[2*i+1].toInt() shl 8)) / 32768f
            offset += count
        }
        left -= n * 2
        return n
    }
    companion object {
        /** Ownership of the stream passes to the caller when the format is unsupported. */
        fun open(input: InputStream): PcmWav? {
            val src = DataInputStream(input.buffered())
            fun tag() = String(ByteArray(4).also { src.readFully(it) }, Charsets.US_ASCII)
            fun size() = Integer.reverseBytes(src.readInt()).toLong() and 0xffffffffL
            fun skip(count: Long) {
                var remaining = count
                while (remaining > 0) {
                    val n = src.skip(remaining)
                    if (n == 0L) { src.readByte(); remaining-- } else remaining -= n
                }
            }
            if (tag() != "RIFF") return null
            size()
            if (tag() != "WAVE") return null
            var pcm = false
            while (true) {
                val kind = tag()
                val len = size()
                when (kind) {
                    "fmt " -> {
                        if (len < 16) return null
                        val format = ByteBuffer.wrap(ByteArray(16).also { src.readFully(it) }).order(ByteOrder.LITTLE_ENDIAN)
                        pcm = format.short.toInt() == 1 && format.short.toInt() == 1 && format.int == 16000 &&
                            format.getShort(14).toInt() == 16
                        if (!pcm) return null
                        skip(len - 16)
                    }
                    "data" -> return if (pcm && len % 2 == 0L) PcmWav(src, len) else null
                    else -> skip(len)
                }
                skip(len and 1L)
            }
        }
    }
}
