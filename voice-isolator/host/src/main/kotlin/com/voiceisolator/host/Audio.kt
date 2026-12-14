package com.voiceisolator.host

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

object Audio {
    data class Track(val mono: FloatArray, val rate: Int)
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

    fun read(bytes: ByteArray): Track {
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        fun tag() = ByteArray(4).also { b.get(it) }.toString(Charsets.US_ASCII)
        require(tag() == "RIFF")
        b.int
        require(tag() == "WAVE")
        var format = 0
        var channels = 0
        var rate = 0
        var bits = 0
        while (b.remaining() >= 8) {
            val id = tag()
            val size = b.int
            val start = b.position()
            require(size in 0..b.remaining())
            if (id == "fmt ") {
                require(size >= 16)
                format = b.short.toInt()
                channels = b.short.toInt()
                rate = b.int
                b.int
                b.short
                bits = b.short.toInt()
                if (format == -2 && size >= 40) format = b.getShort(start + 24).toInt()
            }
            if (id == "data") {
                require(rate > 0 && channels > 0)
                require((format == 1 && bits in listOf(8,16,24,32)) || (format == 3 && bits == 32))
                val samples = FloatArray(size / (bits / 8)) {
                    when {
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
                }
                return Track(mix(samples, channels), rate)
            }
            b.position(start + size + (size and 1))
        }
        error("Missing WAV audio")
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
