package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Test

class ImagePreparationTest {
  @Test
  fun padsPortraitAtTheReferenceSize() {
    val padded = PagePad.pad(Rgb(124, 175, ByteArray(124 * 175 * 3)))
    assertEquals(PagePixelBounds(298, 0, 1451, 2048), padded.bounds)
    assertEquals(2048, padded.picture.width)
    assertEquals(2048, padded.picture.height)
    assertEquals(127, padded.picture.bytes[0].toInt())
    assertEquals(0, padded.picture.bytes[298 * 3].toInt())
  }

  @Test
  fun padsLandscapeAtTheReferenceSize() {
    val padded = PagePad.pad(Rgb(3, 2, ByteArray(3 * 2 * 3)))
    assertEquals(PagePixelBounds(0, 342, 2048, 1365), padded.bounds)
  }

  @Test
  fun referencePillowRgbPixelsMatch() {
    val rgba = listOf(
      intArrayOf(10, 20, 30, 0), intArrayOf(200, 30, 80, 128), intArrayOf(1, 2, 3, 255),
      intArrayOf(68, 172, 14, 64), intArrayOf(4, 220, 240, 192), intArrayOf(120, 1, 255, 255),
    )
    val rgb = rgba.flatMap { pixel -> (0..2).map { PhotoImport.onWhite(pixel[it], pixel[3]) } }.toByteArray()
    val padded = PagePad.pad(Rgb(3, 2, rgb))
    val digest = MessageDigest.getInstance("SHA-256").digest(padded.picture.bytes)
      .joinToString("") { "%02x".format(it.toInt() and 255) }
    // Generated with Pillow 13.0.0 using the reference script's paste and ImageOps.pad calls.
    assertEquals("1d85688ed27e16f3b6a3058eace64509029ac001de155747e9e4d62ff20996d2", digest)
  }

  @Test
  fun compositesTransparencyOntoWhiteBeforeResize() {
    assertEquals(255, PhotoImport.onWhite(0, 0).toInt() and 255)
    assertEquals(127, PhotoImport.onWhite(0, 128).toInt() and 255)
    assertEquals(177, PhotoImport.onWhite(100, 128).toInt() and 255)
    assertEquals(100, PhotoImport.onWhite(100, 255).toInt() and 255)
  }
}
