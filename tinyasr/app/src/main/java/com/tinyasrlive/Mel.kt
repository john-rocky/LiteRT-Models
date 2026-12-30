package com.tinyasrlive

import kotlin.math.*

/** 80 log-mel values every 10 ms from 16 kHz sound. Frame k looks at 25 ms around 10 ms * k. */
internal object Mel {
    const val RATE = 16000
    const val HOP = 160
    const val BINS = 80
    private const val SIZE = 400
    private const val FFT = 512
    const val SILENCE = -15.9424f

    private val window = FloatArray(SIZE) { (0.5 - 0.5 * cos(2 * PI * it / (SIZE - 1))).pow(0.85).toFloat() }
    private val reverse = IntArray(FFT) { Integer.reverse(it) ushr 23 }
    private val cosines = FloatArray(FFT / 2) { cos(2 * PI * it / FFT).toFloat() }
    private val sines = FloatArray(FFT / 2) { -sin(2 * PI * it / FFT).toFloat() }
    private val first = IntArray(BINS)
    private val weights: Array<FloatArray>

    init {
        fun mel(f: Double) = 1127.0 * ln(1 + f / 700.0)
        val low = mel(20.0)
        val step = (mel(7600.0) - low) / (BINS + 1)
        weights = Array(BINS) { j ->
            val l = low + j * step
            val c = l + step
            val r = c + step
            val all = FloatArray(FFT / 2) { i ->
                val b = mel(i * RATE.toDouble() / FFT)
                if (b <= l || b >= r) 0f else (if (b <= c) (b - l) / step else (r - b) / step).toFloat()
            }
            first[j] = all.indexOfFirst { it > 0 }
            all.copyOfRange(first[j], all.indexOfLast { it > 0 } + 1)
        }
    }

    private val re = FloatArray(FFT)
    private val im = FloatArray(FFT)
    private val x = FloatArray(SIZE)

    /**
     * Writes frame [k] of the sound sound[start, end) to [out]. The start is mirrored; after the end comes silence.
     */
    fun frame(sound: FloatArray, start: Int, end: Int, k: Int, out: FloatArray, at: Int) {
        var mean = 0f
        for (i in 0 until SIZE) {
            var p = k * HOP - 120 + i
            if (p < 0) p = -1 - p
            x[i] = if (start + p < end) sound[start + p] else 0f
            mean += x[i]
        }
        mean /= SIZE
        for (i in 0 until SIZE) x[i] -= mean
        for (i in SIZE - 1 downTo 1) x[i] -= 0.97f * x[i - 1]
        x[0] *= 0.03f

        for (i in 0 until FFT) {
            val p = reverse[i]
            re[i] = if (p < SIZE) x[p] * window[p] else 0f
            im[i] = 0f
        }
        var half = 1
        while (half < FFT) {
            val stride = FFT / 2 / half
            var a = 0
            while (a < FFT) {
                for (j in 0 until half) {
                    val c = cosines[j * stride]
                    val s = sines[j * stride]
                    val p = a + j
                    val q = p + half
                    val tr = re[q] * c - im[q] * s
                    val ti = re[q] * s + im[q] * c
                    re[q] = re[p] - tr
                    im[q] = im[p] - ti
                    re[p] += tr
                    im[p] += ti
                }
                a += 2 * half
            }
            half *= 2
        }
        for (j in 0 until BINS) {
            var sum = 0f
            val w = weights[j]
            for (i in w.indices) {
                val b = first[j] + i
                sum += w[i] * (re[b] * re[b] + im[b] * im[b])
            }
            out[at + j] = ln(max(sum, 1.1920929e-7f))
        }
    }
}
