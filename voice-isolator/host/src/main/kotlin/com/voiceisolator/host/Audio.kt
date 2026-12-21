package com.voiceisolator.host

import java.io.DataInputStream
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

object Audio {
    data class Track(val mono: FloatArray, val rate: Int)

    /** Subtract before encoding, in the same mono sample domain as Host.enhance. */
    fun removed(original48k: FloatArray, voice: FloatArray): Track {
        require(original48k.size == voice.size)
        return Track(FloatArray(voice.size) { original48k[it] - voice[it] }, Host.rate)
    }

    fun mix(interleaved: FloatArray, channels: Int): FloatArray {
        require(channels > 0 && interleaved.size % channels == 0)
        if (channels == 1) return interleaved
        return FloatArray(interleaved.size / channels) { i ->
            var sum = 0f
            for (c in 0 until channels) sum += interleaved[i * channels + c]
            sum / channels
        }
    }

    /** Bandlimited sinc with the publisher's kaiser_best rolloff, width and beta. */
    fun resample(x: FloatArray, from: Int): FloatArray {
        require(from > 0 && x.isNotEmpty())
        if (from == Host.rate) return x
        val cutoff = 0.9475937167399596 * min(1.0, Host.rate.toDouble() / from)
        val radius = ceil(64 / cutoff).toInt()
        val beta = 14.769656459379492
        val norm = i0(beta)
        fun gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)
        val divisor = gcd(Host.rate, from)
        val phases = Host.rate / divisor
        val sourceStep = from / divisor
        val kernels = arrayOfNulls<DoubleArray>(phases)
        val length = (x.size.toLong() * Host.rate + from - 1) / from
        require(length <= Int.MAX_VALUE)
        return FloatArray(length.toInt()) { i ->
            val time = i.toLong() * sourceStep
            val base = (time / phases).toInt()
            val phase = (time % phases).toInt()
            val kernel = kernels[phase] ?: DoubleArray(2 * radius + 1) { tap ->
                val v = (tap - radius - phase.toDouble() / phases) * cutoff
                if (abs(v) >= 64) 0.0 else {
                    val sinc = if (v == 0.0) 1.0 else sin(PI*v)/(PI*v)
                    cutoff * sinc * i0(beta * sqrt(1 - (v/64).pow(2))) / norm
                }
            }.also { kernels[phase] = it }
            var sum = 0.0
            for (j in max(0, base - radius)..min(x.lastIndex, base + radius))
                sum += x[j] * kernel[j - base + radius]
            sum.toFloat()
        }
    }

    private fun i0(x: Double): Double {
        var term = 1.0
        var sum = term
        for (k in 1..50) {
            term *= (x / (2*k)).pow(2)
            sum += term
            if (term < 1e-16 * sum) break
        }
        return sum
    }

    const val maxSeconds = 120
    const val durationError = "Recording too long. Choose or record up to 120 seconds."

    fun checkDuration(frames: Long, rate: Int) {
        require(rate > 0)
        check(frames <= maxSeconds.toLong() * rate) { durationError }
    }

    fun read(bytes: ByteArray): Track = read(bytes.inputStream(), bytes.size.toLong())

    fun read(file: File): Track = file.inputStream().use { read(it, file.length()) }

    /** Inspect chunk sizes before allocating audio. Mix in blocks so only mono needs a full buffer. */
    private fun read(input: InputStream, length: Long): Track {
        val stream = DataInputStream(input.buffered())
        fun tag() = ByteArray(4).also { stream.readFully(it) }.toString(Charsets.US_ASCII)
        fun int() = Integer.reverseBytes(stream.readInt())
        fun short() = java.lang.Short.reverseBytes(stream.readShort()).toInt()
        fun skip(count: Long) {
            var left = count
            while (left > 0) {
                val n = stream.skip(left)
                require(n > 0) { "Truncated WAV" }
                left -= n
            }
        }
        require(tag() == "RIFF")
        int()
        require(tag() == "WAVE")
        var format = 0
        var channels = 0
        var rate = 0
        var bits = 0
        var remaining = length - 12
        while (remaining >= 8) {
            val id = tag()
            val size = int().toLong() and 0xffffffffL
            remaining -= 8
            require(size <= remaining)
            val padded = size + (size and 1L)
            remaining -= padded
            when (id) {
                "fmt " -> {
                    require(size >= 16)
                    format = short()
                    channels = short()
                    rate = int()
                    skip(6)
                    bits = short()
                    if (format == -2 && size >= 40) {
                        skip(8)
                        format = short()
                        skip(padded - 26)
                    } else skip(padded - 16)
                }
                "data" -> {
                    require(rate > 0 && channels > 0)
                    require((format == 1 && bits in listOf(8,16,24,32)) || (format == 3 && bits == 32))
                    val frameBytes = channels * (bits / 8)
                    require(size % frameBytes == 0L)
                    val frames = size / frameBytes
                    checkDuration(frames, rate)
                    require(frames <= Int.MAX_VALUE)
                    val mono = FloatArray(frames.toInt())
                    val block = ByteBuffer.allocate(max(16384, frameBytes)).order(ByteOrder.LITTLE_ENDIAN)
                    var offset = 0
                    while (offset < mono.size) {
                        val count = min(mono.size - offset, block.capacity() / frameBytes)
                        stream.readFully(block.array(), 0, count * frameBytes)
                        block.rewind()
                        repeat(count) {
                            var sum = 0f
                            repeat(channels) { sum += sample(block, format, bits) }
                            mono[offset++] = sum / channels
                        }
                    }
                    return Track(mono, rate)
                }
                else -> skip(padded)
            }
        }
        error("Missing WAV audio")
    }

    private fun sample(b: ByteBuffer, format: Int, bits: Int): Float = when {
        format == 3 -> b.float
        bits == 8 -> ((b.get().toInt() and 255) - 128) / 128f
        bits == 16 -> b.short / 32768f
        bits == 24 -> {
            val lo = b.get().toInt() and 255
            val mid = b.get().toInt() and 255
            (lo + (mid shl 8) + (b.get().toInt() shl 16)) / 8388608f
        }
        else -> b.int / 2147483648f
    }

    fun write(file: File, x: FloatArray) {
        val b = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        fun tag(s: String) { b.put(s.toByteArray(Charsets.US_ASCII)) }
        tag("RIFF"); b.putInt(36 + 4*x.size); tag("WAVE"); tag("fmt "); b.putInt(16)
        b.putShort(3); b.putShort(1); b.putInt(Host.rate); b.putInt(4*Host.rate)
        b.putShort(4); b.putShort(32); tag("data"); b.putInt(4*x.size)
        file.outputStream().buffered().use { stream ->
            stream.write(b.array())
            val chunk = ByteBuffer.allocate(16384).order(ByteOrder.LITTLE_ENDIAN)
            for (v in x) {
                if (!chunk.hasRemaining()) { stream.write(chunk.array()); chunk.clear() }
                chunk.putFloat(v)
            }
            stream.write(chunk.array(), 0, chunk.position())
        }
    }
}
