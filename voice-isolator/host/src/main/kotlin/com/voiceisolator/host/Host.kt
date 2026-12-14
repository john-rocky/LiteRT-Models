// SPDX-License-Identifier: Apache-2.0
package com.voiceisolator.host

import kotlin.math.*

/** Offline host for the fixed-shape serving_default signature. */
object Host {
    const val rate = 48000
    const val window = 8 * rate
    const val overlap = 2 * rate
    const val hop = 480
    const val fftSize = 2048
    const val bins = fftSize / 2 + 1
    const val frames = window / hop + 1
    private val hann = DoubleArray(fftSize) { .5 - .5 * cos(2 * PI * it / fftSize) }
    private val cosine = DoubleArray(fftSize / 2) { cos(2 * PI * it / fftSize) }
    private val sine = DoubleArray(fftSize / 2) { sin(2 * PI * it / fftSize) }
    private val reversed = IntArray(fftSize) { Integer.reverse(it) ushr 21 }

    private fun fft(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
        for (i in re.indices) {
            val j = reversed[i]
            if (i < j) {
                val r = re[i]
                val s = im[i]
                re[i] = re[j]
                im[i] = im[j]
                re[j] = r
                im[j] = s
            }
        }
        var width = 2
        while (width <= fftSize) {
            val half = width / 2
            for (base in re.indices step width) for (offset in 0 until half) {
                val i = base + offset
                val j = i + half
                val k = offset * (fftSize / width)
                val c = cosine[k]
                val s = if (inverse) sine[k] else -sine[k]
                val r = c * re[j] - s * im[j]
                val b = c * im[j] + s * re[j]
                re[j] = re[i] - r
                im[j] = im[i] - b
                re[i] += r
                im[i] += b
            }
            width *= 2
        }
    }

    fun analyzeFrame(audio: FloatArray, center: Int, re: DoubleArray, im: DoubleArray) {
        for (i in re.indices) {
            var j = center + i - fftSize / 2
            if (audio.size > fftSize / 2) {
                if (j < 0) j = -j
                if (j >= audio.size) j = audio.size - 2 - (j - audio.size)
            }
            re[i] = if (j in audio.indices) audio[j] * hann[i] else 0.0
        }
        im.fill(0.0)
        fft(re, im, false)
    }

    data class Inputs(val spectrum: FloatArray, val validFrames: FloatArray)

    fun stft(audio: FloatArray): Inputs {
        require(audio.size in 1..window)
        val valid = audio.size / hop + 1
        val spectrum = FloatArray(frames * bins * 2)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        for (t in 0 until valid) {
            analyzeFrame(audio, t * hop, re, im)
            for (k in 0 until bins) {
                val index = (t * bins + k) * 2
                spectrum[index] = re[k].toFloat()
                spectrum[index + 1] = im[k].toFloat()
            }
        }
        return Inputs(spectrum, FloatArray(frames) { if (it < valid) 1f else 0f })
    }

    private fun synthesize(x: FloatArray, spectrum: FloatArray, raw: FloatArray): FloatArray {
        require(raw.size == bins * frames * 4)
        val sum = DoubleArray(x.size)
        val weight = DoubleArray(x.size)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        for (t in 0..x.size / hop) {
            for (k in 0 until bins) {
                val i = (t * bins + k) * 2
                val j = (k * frames + t) * 4
                val r = spectrum[i].toDouble()
                val b = spectrum[i + 1].toDouble()
                val mr = 2 * tanh(raw[j].toDouble())
                val mi = 2 * tanh(raw[j + 1].toDouble())
                val dr = tanh(raw[j + 2].toDouble())
                val di = tanh(raw[j + 3].toDouble())
                val scale = .5 * sqrt(r*r + b*b) / max(1.0, sqrt(dr*dr + di*di))
                re[k] = r * mr - b * mi + dr * scale
                im[k] = if (k == 0 || k == bins - 1) 0.0 else r * mi + b * mr + di * scale
                if (k in 1 until bins - 1) {
                    re[fftSize - k] = re[k]
                    im[fftSize - k] = -im[k]
                }
            }
            fft(re, im, true)
            val start = t * hop - fftSize / 2
            for (i in max(0, -start) until min(fftSize, x.size - start)) {
                sum[start + i] += re[i] * hann[i] / fftSize
                weight[start + i] += hann[i] * hann[i]
            }
        }
        return FloatArray(x.size) { (x[it] + sum[it] / weight[it]).toFloat() }
    }

    fun starts(samples: Int): List<Int> {
        require(samples > 0)
        if (samples <= window) return listOf(0)
        return (0 until samples - window step window - overlap).toList() + (samples - window)
    }

    /** Callback receives the finalized prefix after each graph call, including its crossfade. */
    fun enhance(audio: FloatArray, graph: (Inputs) -> FloatArray,
                progress: (FloatArray, Int) -> Unit = { _, _ -> }): FloatArray {
        val starts = starts(audio.size)
        val output = FloatArray(audio.size)
        for ((index, start) in starts.withIndex()) {
            val end = start + min(window, audio.size)
            val x = audio.copyOfRange(start, end)
            val inputs = stft(x)
            val voice = synthesize(x, inputs.spectrum, graph(inputs))
            val fadeStart = if (index == 0) start else starts[index - 1] + window - overlap
            for (p in fadeStart until end) {
                val v = voice[p - start]
                output[p] = if (index > 0 && p - fadeStart < overlap) {
                    val w = (p - fadeStart).toDouble() / (overlap - 1)
                    ((1 - w) * output[p] + w * v).toFloat()
                } else v
                check(output[p].isFinite()) { "Non-finite graph result" }
            }
            progress(output, if (end == audio.size) end else end - overlap)
        }
        return output
    }
}
