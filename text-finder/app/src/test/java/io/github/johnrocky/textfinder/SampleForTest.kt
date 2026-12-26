package io.github.johnrocky.textfinder

import org.junit.Assert.assertEquals
import org.junit.Test

class SampleForTest {
    @Test
    fun keepsPhotosWithinTheLimit() {
        assertEquals(1, sampleFor(1080, 1440))
        assertEquals(1, sampleFor(4320, 3240))
        assertEquals(1, sampleFor(4000, 4000))
        assertEquals(1, sampleFor(-1, -1))
    }

    @Test
    fun reducesLargerPhotos() {
        assertEquals(2, sampleFor(4002, 4000))
        assertEquals(2, sampleFor(8192, 6144))
        assertEquals(4, sampleFor(16320, 12240))
    }
}
