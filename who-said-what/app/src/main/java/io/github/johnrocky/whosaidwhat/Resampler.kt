package io.github.johnrocky.whosaidwhat

import kotlin.math.ceil
import kotlin.math.sin
import kotlin.math.sqrt

class Resampler(from: Int, to: Int = 16000) {
    private val step: Int
    private val divisor: Int
    private val right: Int
    private val kernels: Array<FloatArray>
    private var buffer: FloatArray
    private var used: Int
    private var phase = 0L
    private var input = 0L
    private var output = 0L
    private var finished = false

    init {
        require(from > 0 && to > 0)
        var a = from
        var b = to
        while (b != 0) {
            val remainder = a % b
            a = b
            b = remainder
        }
        step = from / a
        divisor = to / a
        val ratio = maxOf(1.0, from.toDouble() / to)
        right = if (from == to) 0 else 2 * ceil(10 * ratio).toInt()
        val phases = minOf(divisor, 1024)
        // Center the transition between 7 and 8.8 kHz at a 16 kHz output rate.
        val cutoff = 2 * (7900.0 / 16000) / ratio
        val beta = 6.76
        val scale = bessel(beta)
        kernels = if (right == 0) emptyArray() else Array(phases + 1) { p ->
            val weights = DoubleArray(2 * right) { i ->
                val x = i - (right - 1) - p.toDouble() / phases
                val kaiser = bessel(beta * sqrt(1 - (x / right) * (x / right))) / scale
                val sinc = if (x == 0.0) cutoff else sin(Math.PI * cutoff * x) / (Math.PI * x)
                kaiser * sinc
            }
            val sum = weights.sum()
            FloatArray(weights.size) { (weights[it] / sum).toFloat() }
        }
        used = maxOf(0, right - 1)
        buffer = FloatArray(2 * right)
    }

    fun push(x: FloatArray, count: Int = x.size): FloatArray {
        require(count in 0..x.size)
        check(!finished)
        if (right == 0) return x.copyOf(count)
        input += count
        if (used + count + right > buffer.size) buffer = buffer.copyOf(used + count + right)
        x.copyInto(buffer, used, 0, count)
        used += count
        val ready = (maxOf(0L, input - right) * divisor + step - 1) / step
        return render(ready)
    }

    fun finish(): FloatArray {
        if (finished || right == 0) {
            finished = true
            return FloatArray(0)
        }
        finished = true
        // Pad the lookahead while keeping sample zero at input time zero.
        buffer.fill(0f, used, used + right)
        return render((input * divisor + step / 2) / step)
    }

    private fun render(ready: Long): FloatArray {
        val result = FloatArray((ready - output).toInt())
        val samples = buffer
        val phases = kernels.lastIndex
        var start = 0
        var fraction = phase
        for (i in result.indices) {
            val weights = kernels[((fraction * phases + divisor / 2) / divisor).toInt()]
            // Independent sums keep the multiply-adds from waiting on one another.
            var a = 0f
            var b = 0f
            var c = 0f
            var d = 0f
            var k = 0
            while (k < weights.size) {
                val j = start + k
                a += samples[j] * weights[k]
                b += samples[j + 1] * weights[k + 1]
                c += samples[j + 2] * weights[k + 2]
                d += samples[j + 3] * weights[k + 3]
                k += 4
            }
            result[i] = (a + b) + (c + d)
            fraction += step
            start += (fraction / divisor).toInt()
            fraction %= divisor
        }
        if (!finished && start != 0) {
            samples.copyInto(samples, 0, start, used)
            used -= start
        }
        phase = fraction
        output = ready
        return result
    }

    private fun bessel(x: Double): Double {
        var sum = 1.0
        var term = 1.0
        for (k in 1..16) {
            term *= (x * x) / (4 * k * k)
            sum += term
        }
        return sum
    }
}
