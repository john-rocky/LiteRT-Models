package io.github.johnrocky.litert.formulareader

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File
import kotlin.math.ceil

internal object Photo {
  fun open(file: File): Raster {
    val options =
      BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
        inPremultiplied = false
        inScaled = false
      }
    val bitmap =
      file.inputStream().use { BitmapFactory.decodeStream(sampleStream(it), null, options) }
        ?: error("Could not open this picture.")
    val raster =
      try {
        Raster(bitmap.width, bitmap.height, IntArray(bitmap.width * bitmap.height)).also {
          bitmap.getPixels(it.pixels, 0, it.width, 0, 0, it.width, it.height)
        }
      } finally {
        bitmap.recycle()
      }
    val direction = ExifInterface(file).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)
    return raster.oriented(direction)
  }

  fun preview(image: Raster): Bitmap {
    val step = ceil(maxOf(image.width, image.height) / 2400.0).toInt()
    if (step == 1)
      return Bitmap.createBitmap(image.pixels, image.width, image.height, Bitmap.Config.ARGB_8888)
    val w = (image.width + step - 1) / step
    val h = (image.height + step - 1) / step
    val pixels = IntArray(w * h) { i -> image.pixels[(i / w * step) * image.width + i % w * step] }
    return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
  }
}
