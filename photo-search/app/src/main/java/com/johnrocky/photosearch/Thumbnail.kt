package com.johnrocky.photosearch

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.IOException
import kotlin.math.roundToInt

// Thumbnails are at most 448 pixels on the long side.
internal fun Photo.thumbnail(context: Context): Bitmap {
    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    open(context).use { BitmapFactory.decodeStream(it, null, options) }
    val longSide = maxOf(options.outWidth, options.outHeight)
    options.inJustDecodeBounds = false
    var sample = 1
    while (longSide / sample >= 896) sample *= 2
    options.inSampleSize = sample
    val bitmap =
        open(context).use { BitmapFactory.decodeStream(it, null, options) }
            ?: throw IOException("Cannot decode photo $id")
    val factor = 448.0 / maxOf(bitmap.width, bitmap.height)
    if (factor >= 1) return bitmap
    val scaled =
        Bitmap.createScaledBitmap(
            bitmap,
            (bitmap.width * factor).roundToInt().coerceAtLeast(1),
            (bitmap.height * factor).roundToInt().coerceAtLeast(1),
            true,
        )
    bitmap.recycle()
    return scaled
}
