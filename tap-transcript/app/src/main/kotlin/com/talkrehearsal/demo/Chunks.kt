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

/** Splits audio longer than the model's 30-second window into pieces the model can take one at a time. */
internal object Chunks {
    const val PIECE = RATE * 30
    private const val EARLIEST = RATE * 20
    private const val WINDOW = RATE / 5

    /**
     * Piece boundaries in samples, first 0 and last pcm.size. Each piece is at most 30 s; a piece that must end
     * early ends in the quietest 0.2 s between 20 s and 30 s into it, so a cut rarely falls inside a word.
     */
    fun boundaries(pcm: FloatArray): IntArray {
        val cuts = mutableListOf(0)
        var start = 0
        val step = WINDOW / 2
        while (pcm.size - start > PIECE) {
            val lo = start + EARLIEST
            val hi = start + PIECE - WINDOW
            var best = lo
            var bestEnergy = Double.MAX_VALUE
            var i = lo
            while (i < hi) {
                var sum = 0.0
                for (j in i until i + WINDOW) { val v = pcm[j].toDouble(); sum += v * v }
                if (sum < bestEnergy) { bestEnergy = sum; best = i }
                i += step
            }
            start = best + step
            cuts += start
        }
        cuts += pcm.size
        return cuts.toIntArray()
    }
}
