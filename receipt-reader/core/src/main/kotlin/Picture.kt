package io.github.johnrocky.litert.ovisreceipt

import kotlin.math.abs
import kotlin.math.round

/** Unpremultiplied RGB samples packed as 0xAARRGGBB. The resize uses only RGB. */
data class Raster(val width: Int, val height: Int, val pixels: IntArray) {
  init {
    require(width > 0 && height > 0 && width.toLong() * height == pixels.size.toLong())
  }

  /** Apply the EXIF transformation before computing the portrait canvas. */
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

/** The reference script's white canvas and separable Pillow bicubic filter. */
object Picture {
  const val WIDTH = 768
  const val HEIGHT = 1344
  private const val SHIFT = 22
  private const val UNIT = 1 shl SHIFT

  private data class Filter(val start: Int, val weights: IntArray)

  private fun filters(input: Int, output: Int): List<Filter> {
    val scale = input.toDouble() / output
    val stretch = maxOf(1.0, scale)
    return List(output) { index ->
      val center = (index + 0.5) * scale
      val start = maxOf(0, (center - 2 * stretch + 0.5).toInt())
      val end = minOf(input, (center + 2 * stretch + 0.5).toInt())
      val weights =
        DoubleArray(end - start) { i ->
          val x = abs((start + i - center + 0.5) / stretch)
          when {
            x < 1.0 -> ((1.5 * x - 2.5) * x * x + 1)
            x < 2.0 -> (((x - 5) * x + 8) * x - 4) * -0.5
            else -> 0.0
          }
        }
      val sum = weights.sum()
      Filter(
        start,
        IntArray(weights.size) { i ->
          val weight = weights[i] / sum * UNIT
          (weight + if (weight < 0) -0.5 else 0.5).toInt()
        },
      )
    }
  }

  private inline fun sample(weights: IntArray, pixel: (Int) -> Int): Int {
    var red = UNIT / 2
    var green = UNIT / 2
    var blue = UNIT / 2
    for (i in weights.indices) {
      val color = pixel(i)
      red += (color ushr 16 and 255) * weights[i]
      green += (color ushr 8 and 255) * weights[i]
      blue += (color and 255) * weights[i]
    }
    return (0xff shl 24) or
      ((red shr SHIFT).coerceIn(0, 255) shl 16) or
      ((green shr SHIFT).coerceIn(0, 255) shl 8) or
      (blue shr SHIFT).coerceIn(0, 255)
  }

  /** Resize the logical padded image, storing only the horizontal pass over real rows. */
  fun prepare(raw: Raster, orientation: Int): Raster {
    val image = raw.oriented(orientation)
    val canvasWidth = maxOf(image.width, round(image.height * (WIDTH.toDouble() / HEIGHT)).toInt())
    val canvasHeight = maxOf(image.height, round(image.width * (HEIGHT.toDouble() / WIDTH)).toInt())
    val left = (canvasWidth - image.width) / 2
    val top = (canvasHeight - image.height) / 2
    val horizontal = IntArray(image.height * WIDTH)
    val xs = filters(canvasWidth, WIDTH)
    for (y in 0 until image.height) for (x in xs.indices) {
      val filter = xs[x]
      horizontal[y * WIDTH + x] =
        sample(filter.weights) { i ->
          val sourceX = filter.start + i - left
          if (sourceX in 0 until image.width) image.pixels[y * image.width + sourceX] else -1
        }
    }
    val result = IntArray(WIDTH * HEIGHT)
    val ys = filters(canvasHeight, HEIGHT)
    for (y in ys.indices) {
      val filter = ys[y]
      for (x in 0 until WIDTH) {
        result[y * WIDTH + x] =
          sample(filter.weights) { i ->
            val sourceY = filter.start + i - top
            if (sourceY in 0 until image.height) horizontal[sourceY * WIDTH + x] else -1
          }
      }
    }
    return Raster(WIDTH, HEIGHT, result)
  }
}
