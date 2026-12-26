package io.github.johnrocky.textfinder

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import io.github.johnrocky.textfinder.ocr.Raster
import java.io.InputStream
import kotlin.math.roundToInt

/** UI-owned state for one chosen photo; the source can be opened by a background worker. */
internal class PileEntry(
    var name: String,
    val open: () -> InputStream,
    val resolveName: (() -> String)? = null,
) {
    var thumbnail: Bitmap? = null
    var photo: PhotoRead? = null
    var error: String? = null
}

/** Decode a bounded preview, independently of OCR. Open a fresh stream for each decode. */
internal fun loadPreview(open: () -> InputStream, limit: Int): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    open().use { BitmapFactory.decodeStream(it, null, bounds) }
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
    val options = BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
        inScaled = false
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample / 2 >= limit) sample *= 2
        inSampleSize = sample
    }
    val bitmap = open().use { BitmapFactory.decodeStream(it, null, options) } ?: return null
    val preview = boundedPreview(bitmap, limit)
    val orientation = open().use { storedOrientation(it) }
    if (orientation !in 2..8) return preview
    val pixels = IntArray(preview.width * preview.height)
    preview.getPixels(pixels, 0, preview.width, 0, 0, preview.width, preview.height)
    val turned = upright(Raster(preview.width, preview.height, pixels), orientation)
    preview.recycle()
    return Bitmap.createBitmap(turned.pixels, turned.width, turned.height, Bitmap.Config.ARGB_8888)
}

/** Takes ownership of the supplied bitmap and returns a preview at most limit pixels on either axis. */
internal fun boundedPreview(bitmap: Bitmap, limit: Int): Bitmap {
    val scale = minOf(1.0, limit.toDouble() / maxOf(bitmap.width, bitmap.height))
    if (scale == 1.0) return bitmap
    val smaller = Bitmap.createScaledBitmap(bitmap,
        maxOf(1, (bitmap.width * scale).roundToInt()),
        maxOf(1, (bitmap.height * scale).roundToInt()), true)
    if (smaller !== bitmap) bitmap.recycle()
    return smaller
}
