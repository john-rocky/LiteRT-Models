package com.johnrocky.askphoto

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.OpenableColumns
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer

internal data class Photo(val name: String, val preview: Bitmap, val jpeg: ByteArray)

internal object Photos {
    private const val BILL_ASSET = "examples/water-bill.jpg"
    private const val MAX_IMAGE_EDGE = 2_048

    fun example(context: Context): Photo {
        val jpeg = context.assets.open(BILL_ASSET).use { it.readBytes() }
        val bitmap = decode(ImageDecoder.createSource(ByteBuffer.wrap(jpeg)))
        return Photo("water-bill.jpg", bitmap, jpeg)
    }

    fun picked(context: Context, uri: Uri): Photo {
        val resolver = context.contentResolver
        val name = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
        return normalized(name ?: "photo", ImageDecoder.createSource(resolver, uri))
    }

    fun fromLaunch(context: Context, path: String): Photo {
        val files = context.filesDir.canonicalFile
        val requested = File(path)
        val photo = if (requested.isAbsolute) requested.canonicalFile else File(files, path).canonicalFile
        if (!photo.toPath().startsWith(files.toPath()) || !photo.isFile) {
            throw IOException("Photo must be a file in the app's files directory.")
        }
        return normalized(photo.name, ImageDecoder.createSource(photo))
    }

    private fun normalized(name: String, source: ImageDecoder.Source): Photo {
        val bitmap = decode(source)
        val jpeg = ByteArrayOutputStream().use { output ->
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 95, output)) {
                throw IOException("Could not encode the photo.")
            }
            output.toByteArray()
        }
        return Photo(name, bitmap, jpeg)
    }

    private fun decode(source: ImageDecoder.Source): Bitmap =
        ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val edge = maxOf(info.size.width, info.size.height)
            if (edge > MAX_IMAGE_EDGE) {
                val width = (info.size.width.toLong() * MAX_IMAGE_EDGE / edge).toInt().coerceAtLeast(1)
                val height = (info.size.height.toLong() * MAX_IMAGE_EDGE / edge).toInt().coerceAtLeast(1)
                decoder.setTargetSize(width, height)
            }
        }
}
