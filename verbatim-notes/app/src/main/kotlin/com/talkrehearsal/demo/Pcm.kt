package com.talkrehearsal.demo

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal const val RATE = 16000
internal const val LIMIT = RATE * 300

internal object Pcm {
    fun decode(source: InputStream): FloatArray = DataInputStream(source.buffered()).use { input ->
        fun id() = ByteArray(4).also(input::readFully).toString(Charsets.US_ASCII)
        fun size() = Integer.reverseBytes(input.readInt()).toLong() and 0xffffffffL
        fun skip(n: Long) {
            var left = n
            while (left > 0) {
                val moved = input.skip(left)
                if (moved == 0L) { input.readByte(); left-- } else left -= moved
            }
        }
        require(id() == "RIFF") { "Choose a PCM WAV file" }
        var remaining = size() - 4
        require(id() == "WAVE") { "Choose a PCM WAV file" }
        var formatOk = false
        while (remaining >= 8) {
            val kind = id()
            val length = size()
            val padded = length + (length and 1)
            require(padded + 8 <= remaining) { "Incomplete WAV chunk" }
            when (kind) {
                "fmt " -> {
                    require(length >= 16)
                    val b = ByteBuffer.wrap(ByteArray(16).also(input::readFully)).order(ByteOrder.LITTLE_ENDIAN)
                    require(b.short.toInt() == 1 && b.short.toInt() == 1 && b.int == RATE &&
                        b.int == RATE * 2 && b.short.toInt() == 2 && b.short.toInt() == 16) {
                        "Choose a 16 kHz mono 16-bit PCM WAV"
                    }
                    formatOk = true
                    skip(padded - 16)
                }
                "data" -> {
                    require(formatOk && length in 2..LIMIT * 2L && length % 2 == 0L) {
                        "Use 16 kHz mono PCM, up to 5 minutes"
                    }
                    val bytes = ByteArray(length.toInt()).also(input::readFully)
                    val samples = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                    return@use FloatArray(samples.remaining()) { samples.get() / 32768f }
                }
                else -> skip(padded)
            }
            remaining -= 8 + padded
        }
        error("WAV has no audio data")
    }
}
