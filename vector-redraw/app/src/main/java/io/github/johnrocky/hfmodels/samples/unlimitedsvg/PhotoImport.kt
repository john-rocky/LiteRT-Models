package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri

internal object PhotoImport {
  data class PreparedImage(val png: ByteArray, val preview: Bitmap)

  // Pillow paste onto white with an 8-bit alpha mask, before bicubic resizing.
  internal fun onWhite(channel: Int, alpha: Int): Byte =
    ((channel * alpha + 255 * (255 - alpha) + 127) / 255).toByte()

  fun prepare(resolver: ContentResolver, uri: Uri): PreparedImage {
    // ImageDecoder applies EXIF orientation. Keep full resolution for the bicubic pass.
    val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { decoder, _, _ ->
      decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
      decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
      decoder.setUnpremultipliedRequired(true)
    }
    val picture = try {
      val pixels = ByteArray(bitmap.width * bitmap.height * 3)
      val row = IntArray(bitmap.width)
      var offset = 0
      for (y in 0 until bitmap.height) {
        bitmap.getPixels(row, 0, row.size, 0, y, row.size, 1)
        for (color in row) {
          val alpha = color ushr 24
          pixels[offset++] = onWhite((color shr 16) and 255, alpha)
          pixels[offset++] = onWhite((color shr 8) and 255, alpha)
          pixels[offset++] = onWhite(color and 255, alpha)
        }
      }
      Rgb(bitmap.width, bitmap.height, pixels)
    } finally {
      bitmap.recycle()
    }
    val padded = PagePad.pad(picture)
    val bounds = padded.bounds
    val previewPixels = IntArray(bounds.width * bounds.height)
    for (y in 0 until bounds.height) {
      var offset = ((y + bounds.top) * PagePad.SIZE + bounds.left) * 3
      for (x in 0 until bounds.width) {
        val r = padded.picture.bytes[offset++].toInt() and 255
        val g = padded.picture.bytes[offset++].toInt() and 255
        val b = padded.picture.bytes[offset++].toInt() and 255
        previewPixels[y * bounds.width + x] = 0xff000000.toInt() or (r shl 16) or (g shl 8) or b
      }
    }
    val png = PagePad.png(padded.picture)
    val preview = Bitmap.createBitmap(previewPixels, bounds.width, bounds.height, Bitmap.Config.ARGB_8888)
    return PreparedImage(png, preview)
  }
}
