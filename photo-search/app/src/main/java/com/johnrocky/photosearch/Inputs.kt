package com.johnrocky.photosearch

import android.graphics.BitmapFactory
import java.io.InputStream
import kotlin.math.*

class Caption(ids: IntArray) {
    val tokens = ids.copyOf(144)
    val mask = IntArray(144) { if (it < ids.size) 1 else 0 }
}

class Frame(val pixels: FloatArray, height: Int, width: Int) {
    val patch = IntArray(1024) { if (it / 32 < height / 14 && it % 32 < width / 14) 1 else 0 }
    val sources =
        IntArray(height / 28 * (width / 28)) { it / (width / 28) * 16 + it % (width / 28) }
    val rowMask = IntArray(1024) { if (it < sources.size) 1 else 0 }

    fun poolInput(merged: FloatArray): FloatArray {
        require(merged.size == 256 * 1024)
        val rows = FloatArray(1024 * 1024)
        for ((i, source) in sources.withIndex()) {
            merged.copyInto(rows, i * 1024, source * 1024, (source + 1) * 1024)
        }
        return rows
    }
}

private data class Weights(val first: Int, val factors: DoubleArray)

private fun axis(input: Int, output: Int, shrinking: Boolean): List<Weights> {
    val scale = input.toDouble() / output
    return List(output) { i ->
        val left = i * scale
        val first = min(input - 1, floor(left).toInt())
        if (shrinking) {
            val right = min(input.toDouble(), (i + 1) * scale)
            Weights(
                first,
                DoubleArray(ceil(right).toInt() - first) { j ->
                    (min(right, first + j + 1.0) - max(left, (first + j).toDouble())) / scale
                },
            )
        } else {
            val distance = (i + 1 - (first + 1) * (output.toDouble() / input)).toFloat()
            val f =
                if (first == input - 1 || distance <= 0) 0.0
                else (distance - floor(distance)).toDouble()
            Weights(first, if (f == 0.0) doubleArrayOf(1.0) else doubleArrayOf(1 - f, f))
        }
    }
}

fun decodeFrame(stream: InputStream): Frame {
    val bitmap = requireNotNull(BitmapFactory.decodeStream(stream)) { "Cannot decode this photo." }
    try {
        val scale = 448.0 / max(bitmap.width, bitmap.height)
        fun extent(n: Int) = ((max(1, Math.rint(n * scale).toInt()) + 27) / 28) * 28
        val width = extent(bitmap.width)
        val height = extent(bitmap.height)
        val shrink = width <= bitmap.width && height <= bitmap.height
        val horizontal = axis(bitmap.width, width, shrink)
        val vertical = axis(bitmap.height, height, shrink)
        val mean = floatArrayOf(.48145466f, .4578275f, .40821073f)
        val std = floatArrayOf(.26862954f, .26130258f, .27577711f)
        val pixels = FloatArray(3 * 448 * 448)
        val scan = IntArray(bitmap.width)
        val scratch = FloatArray(width * 3)
        val sums = DoubleArray(width * 3)
        var cached = -1
        for ((y, wy) in vertical.withIndex()) {
            sums.fill(0.0)
            for ((dy, weight) in wy.factors.withIndex()) {
                val sourceY = wy.first + dy
                if (sourceY != cached) {
                    bitmap.getPixels(scan, 0, bitmap.width, 0, sourceY, bitmap.width, 1)
                    for ((x, wx) in horizontal.withIndex()) {
                        for (c in 0..2) {
                            var total = 0.0
                            for ((dx, k) in wx.factors.withIndex()) {
                                val byte = (scan[wx.first + dx] ushr (16 - 8 * c)) and 255
                                total += (byte / 255f) * k
                            }
                            scratch[3 * x + c] = total.toFloat()
                        }
                    }
                    cached = sourceY
                }
                for (i in sums.indices) sums[i] += weight * scratch[i]
            }
            for (x in 0 until width) for (c in 0..2) {
                pixels[(c * 448 + y) * 448 + x] = (sums[3 * x + c].toFloat() - mean[c]) / std[c]
            }
        }
        return Frame(pixels, height, width)
    } finally {
        bitmap.recycle()
    }
}

data class Hit(val id: String, val cosine: Double)

fun rank(query: FloatArray, gallery: Map<String, FloatArray>): List<Hit> {
    require(query.size == 1024)
    val queryNorm = sqrt(query.sumOf { it.toDouble() * it })
    require(queryNorm.isFinite() && queryNorm > 0)
    return gallery
        .map { (id, vector) ->
            require(vector.size == query.size)
            var dot = 0.0
            var squared = 0.0
            for (i in query.indices) {
                dot += query[i].toDouble() * vector[i]
                squared += vector[i].toDouble() * vector[i]
            }
            Hit(id, (dot / (queryNorm * sqrt(squared))).also { require(it.isFinite()) })
        }
        .sortedWith(compareByDescending<Hit> { it.cosine }.thenBy { it.id })
}
