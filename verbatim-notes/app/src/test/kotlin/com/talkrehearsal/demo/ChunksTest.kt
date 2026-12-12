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
