package io.github.johnrocky.textfinder.ocr

import org.junit.Assert.*
import org.junit.Test

class InkAndCropTest {
    @Test fun longLineUsesWordGapAndPreservesCjkJoin() {
        val profile = FloatArray(1700) { 200f }
        for (x in 820..839) profile[x] = 0f
        val pieces = splitByInk(profile, profile.size, 870, 960.0)
        assertEquals(listOf(InkPiece(0, 830, false), InkPiece(830, 1700, false)), pieces)
        assertEquals(" ", windowSeparator("hello", "world", false))
        assertEquals("", windowSeparator("hello", "world", true))
        assertEquals("", windowSeparator("日本", "語", false))
    }

    @Test fun tallCropTurnsCounterClockwise() {
        val src = Raster(2, 3, intArrayOf(1, 2, 3, 4, 5, 6))
        val quad = listOf(Point(0.0, 0.0), Point(2.0, 0.0), Point(2.0, 3.0), Point(0.0, 3.0))
        val crop = checkNotNull(cropQuad(src, quad))
        assertTrue(crop.rotated)
        assertEquals(3, crop.raster.width)
        assertEquals(2, crop.raster.height)
        assertArrayEquals(intArrayOf(2, 4, 6, 1, 3, 5), crop.raster.pixels)
    }

    @Test fun truncatedPngAndJpegAreNotices() {
        val cutPng = byteArrayOf(0x89.toByte(), 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0)
        assertTrue(cutShort(cutPng)!!.contains("IEND"))
        val cutJpeg = byteArrayOf(0xff.toByte(), 0xd8.toByte(), 0xff.toByte(), 0xe0.toByte())
        assertTrue(cutShort(cutJpeg)!!.contains("end marker"))
        val jpeg = byteArrayOf(0xff.toByte(), 0xd8.toByte(), 0xff.toByte(), 0xd9.toByte())
        assertNull(cutShort(jpeg))
    }
}
