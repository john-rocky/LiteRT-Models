package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.io.ByteArrayOutputStream
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.math.ceil

/** An RGB picture: 3 bytes per pixel (R, G, B), rows from top to bottom. */
class Rgb(val width: Int, val height: Int, val bytes: ByteArray) {
  init {
    require(width > 0 && height > 0 && bytes.size == width * height * 3) { "bad RGB buffer" }
  }
}

internal data class PagePixelBounds(val left: Int, val top: Int, val width: Int, val height: Int)

internal data class PaddedPage(val picture: Rgb, val bounds: PagePixelBounds)

/**
 * Fit the oriented photo onto the model card's gray square. The resize uses Pillow's two-pass
 * bicubic resampling and the sizes and offsets use half-even rounding as in ImageOps.pad.
 */
object PagePad {
  const val SIZE = 2048
  const val GRAY = 127
  private const val PRECISION_BITS = 32 - 8 - 2

  /** ImageOps.contain + ImageOps.pad with centring (0.5, 0.5) onto a SIZE x SIZE gray square. */
  internal fun pad(src: Rgb): PaddedPage {
    var rw = SIZE
    var rh = SIZE
    val imRatio = src.width.toDouble() / src.height
    if (imRatio != 1.0) {
      if (imRatio > 1.0) {
        val nh = Math.rint(src.height.toDouble() / src.width * SIZE).toInt()
        if (nh != SIZE) rh = nh.coerceAtLeast(1)
      } else {
        val nw = Math.rint(src.width.toDouble() / src.height * SIZE).toInt()
        if (nw != SIZE) rw = nw.coerceAtLeast(1)
      }
    }
    val x0 = Math.rint((SIZE - rw) * 0.5).toInt()
    val y0 = Math.rint((SIZE - rh) * 0.5).toInt()
    val bounds = PagePixelBounds(x0, y0, rw, rh)
    val resized = resize(src, rw, rh)
    if (rw == SIZE && rh == SIZE) return PaddedPage(resized, bounds)
    val out = ByteArray(SIZE * SIZE * 3) { GRAY.toByte() }
    for (y in 0 until rh) {
      System.arraycopy(resized.bytes, y * rw * 3, out, ((y + y0) * SIZE + x0) * 3, rw * 3)
    }
    return PaddedPage(Rgb(SIZE, SIZE, out), bounds)
  }

  private fun bicubic(v: Double): Double {
    val a = -0.5
    var x = v
    if (x < 0.0) x = -x
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a
    return 0.0
  }

  /** Per output position: first source index, tap count, and the fixed-point taps. */
  private class Coeffs(val start: IntArray, val count: IntArray, val taps: Array<IntArray>)

  private fun coeffs(inSize: Int, outSize: Int): Coeffs {
    val scale = inSize.toDouble() / outSize
    val filterscale = if (scale < 1.0) 1.0 else scale
    val support = 2.0 * filterscale
    val ksize = ceil(support).toInt() * 2 + 1
    val start = IntArray(outSize)
    val count = IntArray(outSize)
    val taps = Array(outSize) { IntArray(ksize) }
    val k = DoubleArray(ksize)
    for (xx in 0 until outSize) {
      val center = (xx + 0.5) * scale
      val ss = 1.0 / filterscale
      var xmin = (center - support + 0.5).toInt()
      if (xmin < 0) xmin = 0
      var xmax = (center + support + 0.5).toInt()
      if (xmax > inSize) xmax = inSize
      xmax -= xmin
      var ww = 0.0
      for (x in 0 until xmax) {
        val w = bicubic((x + xmin - center + 0.5) * ss)
        k[x] = w
        ww += w
      }
      for (x in 0 until xmax) {
        if (ww != 0.0) k[x] = k[x] / ww
        taps[xx][x] = if (k[x] < 0) (-0.5 + k[x] * (1 shl PRECISION_BITS)).toInt()
        else (0.5 + k[x] * (1 shl PRECISION_BITS)).toInt()
      }
      start[xx] = xmin
      count[xx] = xmax
    }
    return Coeffs(start, count, taps)
  }

  private fun clip8(v: Int): Byte {
    val s = v shr PRECISION_BITS
    return (if (s < 0) 0 else if (s > 255) 255 else s).toByte()
  }

  /** Pillow's Image.resize(BICUBIC) of an RGB picture: a horizontal pass over the rows the vertical pass reads, then the vertical pass. */
  private fun resize(src: Rgb, outW: Int, outH: Int): Rgb {
    if (outW == src.width && outH == src.height) return src
    val needH = outW != src.width
    val needV = outH != src.height
    val ch = coeffs(src.width, outW)
    val cv = coeffs(src.height, outH)
    val half = 1 shl (PRECISION_BITS - 1)
    var cur = src.bytes
    var curW = src.width
    var row0 = 0
    if (needH) {
      val yFirst = cv.start[0]
      val yLast = cv.start[outH - 1] + cv.count[outH - 1]
      val rows = yLast - yFirst
      val tmp = ByteArray(outW * rows * 3)
      for (yy in 0 until rows) {
        val base = (yy + yFirst) * src.width * 3
        for (xx in 0 until outW) {
          val xmin = ch.start[xx]
          val n = ch.count[xx]
          val k = ch.taps[xx]
          var s0 = half
          var s1 = half
          var s2 = half
          for (x in 0 until n) {
            val q = base + (x + xmin) * 3
            s0 += (cur[q].toInt() and 0xFF) * k[x]
            s1 += (cur[q + 1].toInt() and 0xFF) * k[x]
            s2 += (cur[q + 2].toInt() and 0xFF) * k[x]
          }
          val o = (yy * outW + xx) * 3
          tmp[o] = clip8(s0)
          tmp[o + 1] = clip8(s1)
          tmp[o + 2] = clip8(s2)
        }
      }
      cur = tmp
      curW = outW
      row0 = yFirst
    }
    if (!needV) return Rgb(curW, outH, cur)
    val out = ByteArray(curW * outH * 3)
    for (yy in 0 until outH) {
      val ymin = cv.start[yy] - row0
      val n = cv.count[yy]
      val k = cv.taps[yy]
      for (xx in 0 until curW) {
        var s0 = half
        var s1 = half
        var s2 = half
        for (y in 0 until n) {
          val q = ((y + ymin) * curW + xx) * 3
          s0 += (cur[q].toInt() and 0xFF) * k[y]
          s1 += (cur[q + 1].toInt() and 0xFF) * k[y]
          s2 += (cur[q + 2].toInt() and 0xFF) * k[y]
        }
        val o = (yy * curW + xx) * 3
        out[o] = clip8(s0)
        out[o + 1] = clip8(s1)
        out[o + 2] = clip8(s2)
      }
    }
    return Rgb(curW, outH, out)
  }

  /** An 8-bit RGB PNG (no filter, no colour chunks): the decoder reads back exactly these pixels. */
  fun png(p: Rgb): ByteArray {
    val stride = p.width * 3
    val raw = ByteArray(p.height * (stride + 1))
    for (y in 0 until p.height) {
      raw[y * (stride + 1)] = 0
      System.arraycopy(p.bytes, y * stride, raw, y * (stride + 1) + 1, stride)
    }
    val deflater = Deflater(Deflater.BEST_SPEED)
    val z = ByteArrayOutputStream(raw.size / 4)
    try {
      deflater.setInput(raw)
      deflater.finish()
      val buf = ByteArray(1 shl 16)
      while (!deflater.finished()) {
        val n = deflater.deflate(buf)
        z.write(buf, 0, n)
      }
    } finally {
      deflater.end()
    }
    val out = ByteArrayOutputStream(z.size() + 64)
    out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
    val ihdr = ByteArray(13)
    putInt(ihdr, 0, p.width)
    putInt(ihdr, 4, p.height)
    ihdr[8] = 8 // bit depth
    ihdr[9] = 2 // colour type: RGB
    chunk(out, "IHDR", ihdr)
    chunk(out, "IDAT", z.toByteArray())
    chunk(out, "IEND", ByteArray(0))
    return out.toByteArray()
  }

  private fun putInt(b: ByteArray, at: Int, v: Int) {
    b[at] = (v ushr 24).toByte()
    b[at + 1] = (v ushr 16).toByte()
    b[at + 2] = (v ushr 8).toByte()
    b[at + 3] = v.toByte()
  }

  private fun chunk(out: ByteArrayOutputStream, type: String, data: ByteArray) {
    val len = ByteArray(4)
    putInt(len, 0, data.size)
    out.write(len)
    val t = type.toByteArray(Charsets.US_ASCII)
    out.write(t)
    out.write(data)
    val crc = CRC32()
    crc.update(t)
    crc.update(data)
    val c = ByteArray(4)
    putInt(c, 0, crc.value.toInt())
    out.write(c)
  }

}
