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

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

/** Same undithered mel-major layout as features(x, 3000). Called on one worker. */
internal class Mel(tables: ByteArray) {
    private val hann = FloatArray(400)
    private val weights = FloatArray(128 * 257)
    private val bins = Array(128) { IntArray(0) }
    private val cosines = DoubleArray(256) { cos(2 * PI * it / 512) }
    private val sines = DoubleArray(256) { -sin(2 * PI * it / 512) }
    private val reverse = IntArray(512) { Integer.reverse(it) ushr 23 }

    init {
        val values = ByteBuffer.wrap(tables).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        values.get(hann).get(weights)
        for (m in bins.indices) bins[m] = (0..256).filter { weights[m * 257 + it] != 0f }.toIntArray()
    }

    fun features(pcm: FloatArray): FloatArray {
        val frames = pcm.size / 160
        require(pcm.size <= 480000 && frames >= 2)
        val pre = FloatArray(pcm.size) { if (it == 0) pcm[0] else pcm[it] - 0.97f * pcm[it-1] }
        val out = FloatArray(128 * 3000)
        val real = DoubleArray(512)
        val imag = DoubleArray(512)
        val power = FloatArray(257)
        for (t in 0 until frames) {
            real.fill(0.0)
            imag.fill(0.0)
            for (i in hann.indices) {
                val j = 160 * t + i - 200
                if (j in pre.indices) real[reverse[i + 56]] = (pre[j] * hann[i]).toDouble()
            }
            fft(real, imag)
            for (k in power.indices) power[k] = (real[k]*real[k] + imag[k]*imag[k]).toFloat()
            for (m in bins.indices) {
                var sum = 0f
                for (k in bins[m]) sum += weights[257*m+k] * power[k]
                out[3000*m+t] = ln(sum + 5.9604645e-8f)
            }
        }
        for (m in bins.indices) {
            val base = 3000*m
            var mean = 0.0
            for (t in 0 until frames) mean += out[base+t]
            mean /= frames
            var variance = 0.0
            for (t in 0 until frames) {
                val delta = out[base+t] - mean
                variance += delta * delta
            }
            val scale = sqrt(variance / (frames-1)) + 1e-5
            for (t in 0 until frames) out[base+t] = ((out[base+t] - mean) / scale).toFloat()
        }
        return out
    }

    private fun fft(re: DoubleArray, im: DoubleArray) {
        var half = 1
        while (half < 512) {
            for (base in 0 until 512 step 2*half) {
                for (j in 0 until half) {
                    val a = base + j
                    val b = a + half
                    val k = j * (256 / half)
                    val r = re[b]*cosines[k] - im[b]*sines[k]
                    val i = im[b]*cosines[k] + re[b]*sines[k]
                    re[b] = re[a]-r
                    im[b] = im[a]-i
                    re[a] += r
                    im[a] += i
                }
            }
            half *= 2
        }
    }
}
