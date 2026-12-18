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

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ChunksTest {
    @Test fun shortAudioIsOnePiece() = assertArrayEquals(intArrayOf(0, RATE * 30), Chunks.boundaries(FloatArray(RATE * 30)))

    @Test fun cutsAtTheQuietSpot() {
        val pcm = FloatArray(RATE * 50) { 0.5f }
        val quiet = RATE * 25
        for (i in quiet until quiet + RATE / 5) pcm[i] = 0f
        val cuts = Chunks.boundaries(pcm)
        assertArrayEquals(intArrayOf(0, quiet + RATE / 10, RATE * 50), cuts)
    }

    @Test fun everyPieceFitsTheWindow() {
        val pcm = FloatArray(RATE * 125) { (it % 97) / 97f }
        val cuts = Chunks.boundaries(pcm)
        for (k in 1 until cuts.size) assertTrue(cuts[k] - cuts[k - 1] in 1..Chunks.PIECE)
        assertTrue(cuts.last() == pcm.size)
    }
}
