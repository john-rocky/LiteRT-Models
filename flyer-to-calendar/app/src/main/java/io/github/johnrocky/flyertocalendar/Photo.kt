package io.github.johnrocky.flyertocalendar

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import java.io.ByteArrayOutputStream
import kotlin.math.roundToInt

/** A photo as the screen shows it and as the model gets it. */
class Photo(val bitmap: Bitmap, val png: ByteArray) {
    companion object {
        private const val MOST = 1536

        fun from(source: ImageDecoder.Source): Photo {
            // ImageDecoder turns the photo upright by its EXIF tag.
            val decoded = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val scale = minOf(1.0, MOST.toDouble() / maxOf(info.size.width, info.size.height))
                decoder.setTargetSize((info.size.width * scale).roundToInt().coerceAtLeast(1), (info.size.height * scale).roundToInt().coerceAtLeast(1))
            }
            // Clear parts become white: the model sees three colors, without alpha.
            val flat = Bitmap.createBitmap(decoded.width, decoded.height, Bitmap.Config.ARGB_8888)
            Canvas(flat).apply { drawColor(Color.WHITE); drawBitmap(decoded, 0f, 0f, null) }
            decoded.recycle()
            flat.setHasAlpha(false)
            val png = ByteArrayOutputStream().also { check(flat.compress(Bitmap.CompressFormat.PNG, 100, it)) { "The photo could not be prepared." } }
            return Photo(flat, png.toByteArray())
        }
    }
}
