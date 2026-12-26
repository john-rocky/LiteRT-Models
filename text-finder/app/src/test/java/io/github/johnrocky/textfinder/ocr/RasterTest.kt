package io.github.johnrocky.textfinder.ocr

import org.junit.Assert.*
import org.junit.Test

class RasterTest {
    private fun argb(a: Int, r: Int, g: Int, b: Int): Int =
        (a shl 24) or (r shl 16) or (g shl 8) or b

    private fun gray(value: Int): Int = argb(255, value, value, value)
    private fun raster(w: Int, h: Int, vararg values: Int): Raster = Raster(w, h, values.map(::gray).toIntArray())
    private fun quad(x: Double, y: Double, w: Double, h: Double): Quad = listOf(
        Point(x, y), Point(x + w, y), Point(x + w, y + h), Point(x, y + h),
    )

    @Test fun sampleUsesPixelCentersAndTransparentOutside() {
        val src = Raster(2, 2, intArrayOf(
            argb(255, 0, 10, 20), argb(255, 100, 30, 40),
            argb(0, 200, 50, 60), argb(0, 40, 70, 80),
        ))
        val out = DoubleArray(4)
        // The middle of four pixels gives each a quarter weight (unrounded B, G, R, A).
        sample(src, 1.0, 1.0, out)
        assertArrayEquals(doubleArrayOf(50.0, 40.0, 85.0, 127.5), out, 0.0)
        sample(src, 2.0, 2.0, out)
        assertArrayEquals(doubleArrayOf(80.0, 70.0, 40.0, 0.0), out, 0.0)
        sample(src, 0.0, 0.0, out)
        assertArrayEquals(doubleArrayOf(20.0, 10.0, 0.0, 255.0), out, 0.0)
        sample(src, 2.001, 1.0, out)
        assertArrayEquals(DoubleArray(4), out, 0.0)
    }

    @Test fun regionUsesFractionalFootprintsAndClippedWeights() {
        val src = raster(3, 1, 10, 50, 130)
        // (0.5*10 + 50 + 0.5*130) / 2 = 60.
        assertEquals(gray(60), resizeRegion(src, 0.5, 0.0, 2.0, 1.0, 1, 1)[0, 0])
        // Only 1.5 units are inside the source: (10 + 0.5*50) / 1.5 = 23.333...
        assertEquals(gray(23), resizeRegion(src, -0.5, 0.0, 2.0, 1.0, 1, 1)[0, 0])
        assertEquals(0, resizeRegion(src, -4.0, 0.0, 2.0, 1.0, 1, 1)[0, 0])
        // Bilinear branch: the two centers are at x=0.5 and x=1.0.
        val enlarged = resizeRegion(src, 0.25, 0.0, 1.0, 1.0, 2, 1)
        assertArrayEquals(intArrayOf(gray(10), gray(30)), enlarged.pixels)
    }

    @Test fun detectorUsesBilinearEvenWhenShrinkingAndClampedByteRounding() {
        val src = raster(4, 1, 0, 30, 90, 240)
        // Destination center x=2 lies halfway between values 30 and 90; average of all four is 90.
        assertEquals(gray(60), resizeBilinear(src, 1, 1)[0, 0])
        assertEquals(gray(60), resize(src, 1, 1)[0, 0])
        val det = detPreprocess(src, 1)
        assertEquals(((60 - (.485 * 255).toFloat().toDouble()) / (.229 * 255).toFloat().toDouble()).toFloat(), det[0], 0f)
        // The raw values 0.5, 1.5 and 2.5 round to the nearest even byte.
        val ties = Raster(2, 1, intArrayOf(argb(255, 0, 1, 2), argb(255, 1, 2, 3)))
        assertEquals(argb(255, 0, 2, 2), resizeBilinear(ties, 1, 1)[0, 0])
    }

    @Test fun stripAndStripPixelsUseBoxFilterInBothAxesIfEitherShrinks() {
        val crop = raster(2, 2, 0, 100, 200, 240)
        // Each destination row occupies half of a source row. X is averaged across both columns.
        val strip = smoothResize(crop, 1, 4)
        assertEquals(1, strip.width)
        assertEquals(4, strip.height)
        assertArrayEquals(intArrayOf(gray(50), gray(50), gray(220), gray(220)), strip.pixels)
    }

    @Test fun cropUsesFourthCornerForSizeAndThreeForSampling() {
        val src = raster(4, 2, 0, 30, 90, 240, 100, 110, 140, 200)
        val q = listOf(Point(0.0, 0.0), Point(2.0, 0.0), Point(3.0, 2.0), Point(0.0, 2.0))
        val crop = checkNotNull(cropQuad(src, q))
        // w=3, h=2; x=1/3, 1, 5/3; y=0.5, 1.5. The last x uses 1/6 of the third column.
        assertFalse(crop.rotated)
        assertEquals(3, crop.raster.width)
        assertEquals(2, crop.raster.height)
        assertArrayEquals(intArrayOf(gray(0), gray(15), gray(40), gray(100), gray(105), gray(115)), crop.raster.pixels)
        assertNull(cropQuad(src, quad(0.0, 0.0, 1.0, 0.0000001)))
    }

    @Test fun cropFillsHolesAndCompositesPartialAlpha() {
        val src = raster(2, 1, 10, 90)
        // x=-0.5 is outside; fill with the mean of the two opaque samples, (10+90)/2=50.
        assertArrayEquals(intArrayOf(gray(50), gray(10), gray(90)),
            checkNotNull(cropQuad(src, quad(-1.0, 0.0, 3.0, 1.0))).raster.pixels)
        val alpha = Raster(2, 1, intArrayOf(argb(255, 40, 60, 80), argb(128, 140, 160, 180)))
        // Compose with the opaque sample: 40 + (140-40)*128/255 = 90.196..., and likewise G/B.
        assertArrayEquals(intArrayOf(argb(255, 40, 60, 80), argb(255, 90, 110, 130)),
            checkNotNull(cropQuad(alpha, quad(0.0, 0.0, 2.0, 1.0))).raster.pixels)
        // With no opaque pixels, retain the original transparent channels.
        assertEquals(0, checkNotNull(cropQuad(src, quad(-3.0, 0.0, 1.0, 1.0))).raster[0, 0])
    }

    @Test fun cropPreaveragesAndUsesWidthRatioForBothCoordinates() {
        val src = raster(4, 3, 0, 0, 0, 0, 60, 60, 60, 60, 240, 240, 240, 240)
        // Crop 1.8x1 floors to 1x1, scale=1.8. Source reduces to 2x2 with rows 20 and 180.
        // f=2/4, source center (0.9,2) becomes (0.45,1): halfway between the averaged rows.
        val crop = checkNotNull(cropQuad(src, quad(0.0, 1.5, 1.8, 1.0)))
        assertEquals(gray(100), crop.raster[0, 0])
    }

    @Test fun windowsCopyColumnsOrResizeTheSourceRegion() {
        val src = raster(4, 2, 0, 30, 90, 240, 100, 110, 140, 200)
        val copied = intArrayOf(gray(30), gray(90), gray(110), gray(140))
        assertArrayEquals(copied, copyColumns(src, 1, 2).pixels)
        assertArrayEquals(copied, windowRaster(src, 1, 2, 2, 9).pixels) // Copy retains source height.
        // Each 1.5-column footprint weights one whole column and half its neighbor.
        assertArrayEquals(intArrayOf(gray(50), gray(190), gray(120), gray(180)),
            windowRaster(src, 1, 3, 2).pixels)
    }

    @Test fun cropScaleCopiesAtOneAndRoundsTheResizedDimensions() {
        val src = raster(4, 2, 0, 30, 90, 240, 100, 110, 140, 200)
        assertArrayEquals(intArrayOf(gray(30), gray(90), gray(240), gray(110), gray(140), gray(200)),
            cropScale(src, 1, 0, 3, 2, 1.0).pixels)
        // 3*0.5 rounds up to 2, 2*0.5 to 1. Average columns first: 70,115,220.
        // Footprints produce (70+0.5*115)/1.5=85 and (0.5*115+220)/1.5=185.
        val scaled = cropScale(src, 1, 0, 3, 2, 0.5)
        assertEquals(2, scaled.width)
        assertEquals(1, scaled.height)
        assertArrayEquals(intArrayOf(gray(85), gray(185)), scaled.pixels)
    }
}
