package io.github.johnrocky.textfinder

import android.media.ExifInterface
import io.github.johnrocky.textfinder.ocr.Raster
import java.io.InputStream

/** The orientation stored in a photo file (EXIF, 1 to 8); 1, meaning upright, when there is none. */
internal fun storedOrientation(stream: InputStream): Int = try {
    ExifInterface(stream).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
} catch (_: Exception) {
    ExifInterface.ORIENTATION_NORMAL
}

/** Turns decoded pixels upright: BitmapFactory leaves them as stored, and phones store upright photos sideways. */
internal fun upright(source: Raster, orientation: Int): Raster {
    if (orientation !in 2..8) return source
    val w = source.width
    val h = source.height
    val from = source.pixels
    val outW = if (orientation >= 5) h else w
    val outH = if (orientation >= 5) w else h
    val out = IntArray(outW * outH)
    for (y in 0 until outH) {
        for (x in 0 until outW) {
            val index = when (orientation) {
                2 -> y * w + (w - 1 - x)
                3 -> (h - 1 - y) * w + (w - 1 - x)
                4 -> (h - 1 - y) * w + x
                5 -> x * w + y
                6 -> (h - 1 - x) * w + y
                7 -> (h - 1 - x) * w + (w - 1 - y)
                else -> x * w + (w - 1 - y)
            }
            out[y * outW + x] = from[index]
        }
    }
    return Raster(outW, outH, out)
}
