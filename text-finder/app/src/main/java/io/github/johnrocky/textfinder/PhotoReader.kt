package io.github.johnrocky.textfinder

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import io.github.johnrocky.textfinder.ocr.CUT_HINT
import io.github.johnrocky.textfinder.ocr.Engine
import io.github.johnrocky.textfinder.ocr.Page
import io.github.johnrocky.textfinder.ocr.Raster
import io.github.johnrocky.textfinder.ocr.cutShort
import io.github.johnrocky.textfinder.ocr.nowMs
import io.github.johnrocky.textfinder.ocr.resize
import kotlin.math.roundToInt

internal data class PhotoRead(
    val preview: Bitmap,
    val width: Int,
    val height: Int,
    val page: Page,
    val wholeMs: Double,
    val notice: String?,
)

/** Larger photos are decoded at 1/2, 1/4, ... of their size: two full pixel arrays must fit in the app's heap. */
internal const val MAX_PIXELS = 16_000_000L

/** The power of two that brings width x height to at most MAX_PIXELS; 1 for photos already within it. */
internal fun sampleFor(width: Int, height: Int): Int {
    var sample = 1
    while ((width.toLong() / sample) * (height.toLong() / sample) > MAX_PIXELS) sample *= 2
    return sample
}

internal fun readPhoto(engine: Engine, bytes: () -> ByteArray): PhotoRead {
    val start = nowMs()
    val data = bytes()
    val notice = cutShort(data)?.let { "$it $CUT_HINT" }
    // BitmapFactory does not necessarily match browser color management,
    // truncated-file recovery or canvas alpha compositing. Opaque ARGB_8888 photos have no
    // premultiplied-alpha ambiguity; request unpremultiplied pixels for the OCR array.
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(data, 0, data.size, bounds)
    val options = BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
        inPremultiplied = false
        inScaled = false
        inSampleSize = sampleFor(bounds.outWidth, bounds.outHeight)
    }
    val bitmap = BitmapFactory.decodeByteArray(data, 0, data.size, options)
        ?: error(listOfNotNull("Unreadable image.", notice).joinToString(" "))
    try {
        val stored = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(stored, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val raster = upright(Raster(bitmap.width, bitmap.height, stored), storedOrientation(data.inputStream()))
        val width = raster.width
        val height = raster.height
        val page = engine.read(raster)
        val wholeMs = nowMs() - start
        // Display a bounded-size premultiplied preview; the boxes stay in the coordinates of the loaded, upright photo.
        val scale = minOf(1.0, 1200.0 / maxOf(width, height))
        val small = resize(raster, maxOf(1, (width * scale).roundToInt()), maxOf(1, (height * scale).roundToInt()))
        val preview = Bitmap.createBitmap(small.pixels, small.width, small.height, Bitmap.Config.ARGB_8888)
        return PhotoRead(preview, width, height, page, wholeMs, notice)
    } finally {
        bitmap.recycle()
    }
}
