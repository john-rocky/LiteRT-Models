package io.github.johnrocky.textfinder

import io.github.johnrocky.textfinder.ocr.Raster
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test

class UprightTest {
    // How a file stores the upright picture  1 2 3 / 4 5 6  under each EXIF orientation.
    private val stored = mapOf(
        2 to Raster(3, 2, intArrayOf(3, 2, 1, 6, 5, 4)),
        3 to Raster(3, 2, intArrayOf(6, 5, 4, 3, 2, 1)),
        4 to Raster(3, 2, intArrayOf(4, 5, 6, 1, 2, 3)),
        5 to Raster(2, 3, intArrayOf(1, 4, 2, 5, 3, 6)),
        6 to Raster(2, 3, intArrayOf(3, 6, 2, 5, 1, 4)),
        7 to Raster(2, 3, intArrayOf(6, 3, 5, 2, 4, 1)),
        8 to Raster(2, 3, intArrayOf(4, 1, 5, 2, 6, 3)),
    )

    @Test fun everyStoredOrientationComesOutUpright() {
        for ((orientation, raster) in stored) {
            val result = upright(raster, orientation)
            assertEquals("width $orientation", 3, result.width)
            assertEquals("height $orientation", 2, result.height)
            assertArrayEquals("pixels $orientation", intArrayOf(1, 2, 3, 4, 5, 6), result.pixels)
        }
    }

    @Test fun uprightAndUnknownValuesAreLeftAlone() {
        val raster = Raster(3, 2, intArrayOf(1, 2, 3, 4, 5, 6))
        for (orientation in listOf(0, 1, 9)) assertSame(raster, upright(raster, orientation))
    }
}
