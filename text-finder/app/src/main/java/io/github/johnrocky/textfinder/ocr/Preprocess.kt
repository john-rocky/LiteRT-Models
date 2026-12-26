// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

private val DET_MEAN_RGB = doubleArrayOf(0.406, 0.456, 0.485)
private val DET_STD_RGB = doubleArrayOf(0.225, 0.224, 0.229)

/** TS fround applies to the mean and standard deviation before Double arithmetic. */
fun detPreprocess(src: Raster, size: Int = DET_SIZE): FloatArray {
    val raster = resize(src, size, size)
    val plane = size * size
    val out = FloatArray(3 * plane)
    val m = DET_MEAN_RGB.map { (it * 255).toFloat().toDouble() }
    val s = DET_STD_RGB.map { (it * 255).toFloat().toDouble() }
    for (i in 0 until plane) {
        val pixel = raster.pixels[i]
        out[i] = ((channel(pixel, 0) - m[2]) / s[2]).toFloat()
        out[plane + i] = ((channel(pixel, 8) - m[1]) / s[1]).toFloat()
        out[2 * plane + i] = ((channel(pixel, 16) - m[0]) / s[0]).toFloat()
    }
    return out
}

/** BGR NCHW, with zero in normalized units in the right padding. */
fun recPreprocess(raster: Raster, width: Int): FloatArray {
    require(raster.height == REC_H && raster.width <= width)
    val plane = REC_H * width
    val out = FloatArray(3 * plane)
    for (y in 0 until REC_H) {
        for (x in 0 until raster.width) {
            val pixel = raster[x, y]
            val t = y * width + x
            out[t] = ((channel(pixel, 0) - 127.5) / 127.5).toFloat()
            out[plane + t] = ((channel(pixel, 8) - 127.5) / 127.5).toFloat()
            out[2 * plane + t] = ((channel(pixel, 16) - 127.5) / 127.5).toFloat()
        }
    }
    return out
}
