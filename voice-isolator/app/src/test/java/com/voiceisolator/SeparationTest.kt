package com.voiceisolator

import com.voiceisolator.host.Audio
import com.voiceisolator.host.Waveform
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class SeparationTest {
    @Test fun removedIsExactUnclippedDifferenceAt48kHz() {
        val x = floatArrayOf(.2f, -.75f, .125f, 0f, .9f)
        val y = floatArrayOf(.1f, .6f, .125f, -.25f, -.6f)
        val expected = FloatArray(x.size) { x[it] - y[it] }
        val removed = Audio.removed(x, y)
        assertEquals(48000, removed.rate)
        assertEquals(x.size, removed.mono.size)
        assertArrayEquals(expected, removed.mono, 0f)
        val file = File.createTempFile("example_removed", ".wav")
        try {
            Audio.write(file, removed.mono)
            val saved = Audio.read(file.readBytes())
            assertEquals(48000, saved.rate)
            assertArrayEquals(expected, saved.mono, 0f)
        } finally {
            file.delete()
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMisalignedTracks() {
        Audio.removed(FloatArray(4), FloatArray(3))
    }

    @Test fun unevenColumnsKeepBothExtremaAndOnePeak() {
        val original = floatArrayOf(.1f, .8f, -.1f, -.5f, .3f, .4f, -.2f)
        val voice = floatArrayOf(0f, 0f, .1f, -.25f, .3f, -.6f, .8f)
        val removed = Audio.removed(original, voice).mono
        val wave = Waveform.reduce(listOf(original, voice, removed), 3)
        assertEquals(1f, wave.peak, 0f)
        assertArrayEquals(floatArrayOf(.1f, -.5f, -.2f), wave.tracks[0].min, 0f)
        assertArrayEquals(floatArrayOf(.8f, -.1f, .4f), wave.tracks[0].max, 0f)
        assertArrayEquals(floatArrayOf(0f, -.25f, -.6f), wave.tracks[1].min, 0f)
        assertArrayEquals(floatArrayOf(0f, .1f, .8f), wave.tracks[1].max, 0f)
        assertEquals(-1f, wave.tracks[2].min.last(), 0f)
        assertEquals(.8f, Waveform.reduce(listOf(original), 1).peak, 0f)
    }

    @Test fun silenceAndMoreColumnsThanSamples() {
        val silent = Waveform.reduce(listOf(FloatArray(1)), 4)
        assertTrue(silent.peak > 0f)
        assertArrayEquals(FloatArray(4), silent.tracks.single().max, 0f)
        val repeat = Waveform.reduce(listOf(floatArrayOf(.3f, -.2f)), 4)
        assertArrayEquals(floatArrayOf(.3f, .3f, -.2f, -.2f), repeat.tracks.single().min, 0f)
    }
}
