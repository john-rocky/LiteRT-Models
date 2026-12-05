package com.liveness

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class LivenessMathTest {
    @Test
    fun packsRawBgrPlanes() {
        val plane = LivenessDetector.SIZE * LivenessDetector.SIZE
        val pixels = IntArray(plane)
        pixels[0] = 0xFF1122FF.toInt()
        pixels[1] = 0xFFAB007F.toInt()
        val packed = FloatArray(3 * plane)

        LivenessDetector.packBgr(pixels, packed)

        assertArrayEquals(floatArrayOf(255f, 127f), packed.copyOfRange(0, 2), 0f)
        assertArrayEquals(floatArrayOf(34f, 0f), packed.copyOfRange(plane, plane + 2), 0f)
        assertArrayEquals(floatArrayOf(17f, 171f), packed.copyOfRange(2 * plane, 2 * plane + 2), 0f)
    }

    @Test
    fun landscapeCropKeepsTheCenteredSquare() {
        assertEquals(CropSquare(65, 0, 270), centerSquareCrop(400, 270))
        assertEquals(CropSquare(65, 0, 270), centerSquareCrop(401, 270))
        assertEquals(CropSquare(65, 0, 271), centerSquareCrop(401, 271))
    }

    @Test
    fun portraitCropKeepsTheCenteredSquare() {
        assertEquals(CropSquare(0, 65, 270), centerSquareCrop(270, 400))
        assertEquals(CropSquare(0, 65, 270), centerSquareCrop(270, 401))
        assertEquals(CropSquare(0, 65, 271), centerSquareCrop(271, 401))
    }

    @Test
    fun landscapeGuideMatchesTheSampleRatio() {
        assertGuide(400, 270)
        assertGuide(401, 270)
        assertGuide(401, 271)
    }

    @Test
    fun portraitGuideMatchesTheSampleRatio() {
        assertGuide(270, 400)
        assertGuide(270, 401)
        assertGuide(271, 401)
    }

    private fun assertGuide(width: Int, height: Int) {
        val (left, top, side) = faceGuide(width, height)
        assertEquals(minOf(width, height).toFloat(), side * 2.7f, 0.0001f)
        assertEquals(width / 2f, left + side / 2f, 0.0001f)
        assertEquals(height / 2f, top + side / 2f, 0.0001f)
    }
}
