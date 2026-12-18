/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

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
                    require(formatOk && length in 0..LIMIT * 2L && length % 2 == 0L) {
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

/** Keep a private, seekable copy with the exact sample clock used by inference. */
internal fun writeWave(file: java.io.File, pcm: FloatArray) {
    val length = pcm.size * 2
    val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray()).putInt(length + 36).put("WAVEfmt ".toByteArray())
        .putInt(16).putShort(1).putShort(1).putInt(RATE).putInt(RATE*2)
        .putShort(2).putShort(16).put("data".toByteArray()).putInt(length)
    file.outputStream().buffered().use { out ->
        out.write(header.array())
        for (sample in pcm) {
            val value = (sample * 32768f).toInt().coerceIn(-32768, 32767)
            out.write(value and 255)
            out.write(value ushr 8 and 255)
        }
    }
}
