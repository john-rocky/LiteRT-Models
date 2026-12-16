package io.github.johnrocky.litert.ovisreceipt

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File

/**
 * Read the original samples without premultiplying transparent pixels or applying density scaling.
 */
internal object Photo {
  fun prepare(source: File, png: File): Bitmap {
    val options =
      BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
        inPremultiplied = false
        inScaled = false
      }
    val bitmap =
      checkNotNull(
        source.inputStream().use { BitmapFactory.decodeStream(sampleStream(it), null, options) }
      ) {
        "Could not decode the photo."
      }
    val raster = Raster(bitmap.width, bitmap.height, IntArray(bitmap.width * bitmap.height))
    bitmap.getPixels(raster.pixels, 0, raster.width, 0, 0, raster.width, raster.height)
    bitmap.recycle()
    val orientation = ExifInterface(source).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)
    val prepared = Picture.prepare(raster, orientation)
    val preview =
      Bitmap.createBitmap(prepared.pixels, prepared.width, prepared.height, Bitmap.Config.ARGB_8888)
    preview.setHasAlpha(false)
    png.outputStream().buffered().use {
      check(preview.compress(Bitmap.CompressFormat.PNG, 100, it))
    }
    // Display the selected photo at the available width. Only the runtime needs its white border.
    val width = if (orientation in 5..8) raster.height else raster.width
    val height = if (orientation in 5..8) raster.width else raster.height
    val scale = minOf(prepared.width.toDouble() / width, prepared.height.toDouble() / height)
    val visibleWidth = (scale * width).toInt().coerceIn(1, prepared.width)
    val visibleHeight = (scale * height).toInt().coerceIn(1, prepared.height)
    return Bitmap.createBitmap(
        preview,
        (prepared.width - visibleWidth) / 2,
        (prepared.height - visibleHeight) / 2,
        visibleWidth,
        visibleHeight,
      )
      .also {
        if (it !== preview) preview.recycle()
      }
  }
}
