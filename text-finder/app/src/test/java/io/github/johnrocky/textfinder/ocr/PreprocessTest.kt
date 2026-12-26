package io.github.johnrocky.textfinder.ocr

import org.junit.Assert.*
import org.junit.Test

class PreprocessTest {
    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xff shl 24) or (r shl 16) or (g shl 8) or b

    @Test fun stretchAndNormalizeDetector() {
        val src = Raster(2, 1, intArrayOf(rgb(0, 40, 100), rgb(200, 80, 20)))
        val out = detPreprocess(src, 4)
        val plane = 16
        // TS applies Math.fround(mean*255), Math.fround(std*255), then writes to Float32Array.
        // Center-aligned stretch: x=0,1,2,3 samples -0.25,0.25,0.75,1.25, with clamped edges.
        val expectedRgb = arrayOf(intArrayOf(0, 40, 100), intArrayOf(50, 50, 80),
            intArrayOf(150, 70, 40), intArrayOf(200, 80, 20))
        for (y in 0..3) {
            for (x in 0..3) {
                val (r, g, b) = expectedRgb[x]
                val i = y * 4 + x
                val expectedB = ((b - (.485 * 255).toFloat().toDouble()) / (.229 * 255).toFloat().toDouble()).toFloat()
                val expectedG = ((g - (.456 * 255).toFloat().toDouble()) / (.224 * 255).toFloat().toDouble()).toFloat()
                val expectedR = ((r - (.406 * 255).toFloat().toDouble()) / (.225 * 255).toFloat().toDouble()).toFloat()
                assertEquals(expectedB, out[i], 0f)
                assertEquals(expectedG, out[plane + i], 0f)
                assertEquals(expectedR, out[2 * plane + i], 0f)
            }
        }
    }

    @Test fun recognizerWidthSelectionAndRotation() {
        val expected = mapOf(1 to 320, 320 to 320, 321 to 640, 640 to 640, 641 to 960, 960 to 960, 961 to 960)
        for ((contentWidth, width) in expected) assertEquals(width, recognizerWidth(contentWidth))
        assertEquals(321, naturalWidth(267, 40))
        val rotated = listOf(Point(0.0, 0.0), Point(20.0, 0.0), Point(20.0, 150.0), Point(0.0, 150.0))
        assertEquals(listOf(640), widthsFor(rotated))
        val long = listOf(Point(0.0, 0.0), Point(1001.0, 0.0), Point(1001.0, 48.0), Point(0.0, 48.0))
        assertEquals(listOf(640, 960), widthsFor(long))
    }

    @Test fun recognizerBgrAndZeroPadding() {
        val strip = Raster(1, REC_H, IntArray(REC_H) { rgb(255, 0, 128) })
        val out = recPreprocess(strip, 320)
        val plane = REC_H * 320
        assertEquals(((128 - 127.5) / 127.5).toFloat(), out[0], 0f)
        assertEquals(-1f, out[plane], 0f)
        assertEquals(1f, out[2 * plane], 0f)
        assertEquals(0f, out[1], 0f)
        assertEquals(0f, out[plane + 319], 0f)
        assertEquals(0f, out.last(), 0f)
    }
}
