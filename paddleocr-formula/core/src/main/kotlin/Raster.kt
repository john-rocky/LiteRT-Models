package io.github.johnrocky.litert.formulareader

/** Unpremultiplied RGB samples packed as 0xAARRGGBB. The resize uses only RGB. */
data class Raster(val width: Int, val height: Int, val pixels: IntArray) {
  init {
    require(width > 0 && height > 0 && width.toLong() * height == pixels.size.toLong())
  }

  /** Apply the EXIF transformation before interpreting crop coordinates. */
  fun oriented(orientation: Int): Raster {
    if (orientation !in 2..8) return this
    val resultWidth = if (orientation >= 5) height else width
    val output = IntArray(pixels.size)
    for (y in 0 until height) for (x in 0 until width) {
      val index =
        when (orientation) {
          2 -> y * width + width - 1 - x
          3 -> (height - 1 - y) * width + width - 1 - x
          4 -> (height - 1 - y) * width + x
          5 -> x * height + y
          6 -> x * height + height - 1 - y
          7 -> (width - 1 - x) * height + height - 1 - y
          else -> (width - 1 - x) * height + y
        }
      output[index] = pixels[y * width + x]
    }
    return Raster(resultWidth, output.size / resultWidth, output)
  }
}
