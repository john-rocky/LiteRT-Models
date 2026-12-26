package io.github.johnrocky.whosaidwhat

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

class ResamplerTest {
    @Test
    fun keepsHeightAndTimeAtOneKhz() {
        for (rate in listOf(48000, 44100)) {
            val angle = 2 * Math.PI * 1000 / 16000
            val output = convert(sine(rate, 1000), rate)
            var inPhase = 0.0
            var quadrature = 0.0
            for (i in 160 until output.size - 160) {
                inPhase += output[i] * sin(i * angle)
                quadrature += output[i] * cos(i * angle)
            }
            val height = 2 * hypot(inPhase, quadrature) / (output.size - 320)
            assertTrue(abs(20 * log10(height)) < 0.1)
            assertTrue(abs(atan2(quadrature, inPhase) / angle) < 0.1)
        }
    }

    @Test
    fun keepsSixPointFiveKhz() {
        for (rate in listOf(48000, 44100)) {
            assertTrue(level(convert(sine(rate, 6500), rate)) > -1)
        }
    }

    @Test
    fun rejectsTenKhz() {
        assertTrue(level(convert(sine(48000, 10000), 48000)) <= -60)
    }

    @Test
    fun oddChunksGiveExactlyTheSameSamples() {
        for (rate in listOf(48000, 44100)) {
            val input = sine(rate, 1000)
            val resampler = Resampler(rate)
            val result = FloatArray(16000)
            var read = 0
            var written = 0
            while (read < input.size) {
                val count = minOf(input.size - read, 1 + read % 173)
                val chunk = input.copyOfRange(read, read + count).copyOf(count + 3)
                val output = resampler.push(chunk, count)
                output.copyInto(result, written)
                written += output.size
                read += count
            }
            val rest = resampler.finish()
            rest.copyInto(result, written)
            assertEquals(result.size, written + rest.size)
            assertArrayEquals(convert(input, rate), result, 0f)
        }
    }

    @Test
    fun roundsLengthAfterFinishing() {
        for (rate in listOf(48000, 44100, 8000)) {
            for (count in listOf(1, 7, 44100, 48001)) {
                assertEquals((count * 16000.0 / rate).roundToInt(), convert(FloatArray(count), rate).size)
            }
        }
    }

    @Test
    fun sameRatePassesThrough() {
        val input = floatArrayOf(0.25f, -1f, 0.75f)
        val resampler = Resampler(16000)
        assertArrayEquals(input, resampler.push(input), 0f)
        assertArrayEquals(input.copyOf(2), resampler.push(input, 2), 0f)
        assertEquals(0, resampler.finish().size)
    }

    private fun sine(rate: Int, hz: Int) = FloatArray(rate) { sin(2 * Math.PI * hz * it / rate).toFloat() }

    private fun convert(input: FloatArray, rate: Int): FloatArray {
        val resampler = Resampler(rate)
        return resampler.push(input) + resampler.finish()
    }

    private fun level(output: FloatArray): Double {
        // The middle excludes the finite signal's edges, where the filter sees zeros.
        var energy = 0.0
        for (i in 160 until output.size - 160) energy += output[i].toDouble() * output[i]
        return 20 * log10(sqrt(2 * energy / (output.size - 320)))
    }
}
