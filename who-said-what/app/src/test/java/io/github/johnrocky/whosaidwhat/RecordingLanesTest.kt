package io.github.johnrocky.whosaidwhat

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class RecordingLanesTest {
    @Test
    fun centersAndHeightForOneFourAndEightPeople() {
        for ((centers, height) in listOf(
            floatArrayOf(100f) to 128f,
            floatArrayOf(100f, 144f, 188f, 232f) to 260f,
            FloatArray(8) { 100f + 202f * it / 7 } to 330f,
        )) {
            val lanes = RecordingLanes(centers.size, 832f)
            assertEquals(340f, lanes.greyHeight, 0f)
            assertEquals(128f, lanes.greyHalf, 0.0001f)
            assertEquals(34f, lanes.center(-1), 0f)
            assertArrayEquals(centers, FloatArray(centers.size) { lanes.center(it) }, 0.0001f)
            assertEquals(height, lanes.height, 0.0001f)
        }
    }

    @Test
    fun smallWindowFitsFourPeopleAndKeepsEightRowsApart() {
        val four = RecordingLanes(4, 533f)
        assertEquals(223.86f, four.greyHeight, 0.0001f)
        assertEquals(84.2767f, four.greyHalf, 0.0001f)
        assertEquals(239.85f, four.height, 0.0001f)
        assertArrayEquals(floatArrayOf(100f, 137.2833f, 174.5667f, 211.85f),
            FloatArray(4) { four.center(it) }, 0.0001f)

        val eight = RecordingLanes(8, 533f)
        assertEquals(27f, eight.spacing, 0f)
        assertEquals(317f, eight.height, 0f)
        assertArrayEquals(FloatArray(8) { 100f + 27f * it }, FloatArray(8) { eight.center(it) }, 0f)
    }
}
