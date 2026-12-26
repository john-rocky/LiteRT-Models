// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot

/** Packed ARGB pixels, independent of Android Bitmap. Model inputs use only RGB. */
data class Raster(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height)
    }

    operator fun get(x: Int, y: Int): Int = pixels[y * width + x]
}

internal fun channel(pixel: Int, shift: Int): Int = (pixel ushr shift) and 255

/** Uint8ClampedArray conversion rounds ties to even. Channels are stored B, G, R, A. */
private fun packed(values: DoubleArray): Int {
    var pixel = 0
    for (c in 0..3) {
        val value = Math.rint(values[c]).toInt().coerceIn(0, 255)
        pixel = pixel or (value shl (c * 8))
    }
    return pixel
}

/** Pixel centers are at +0.5. Outside the image is transparent; inside, clamp to edges. */
internal fun sample(src: Raster, x: Double, y: Double, out: DoubleArray) {
    if (x < 0 || y < 0 || x > src.width || y > src.height) {
        out.fill(0.0)
        return
    }
    val fx = (x - 0.5).coerceIn(0.0, src.width - 1.0)
    val fy = (y - 0.5).coerceIn(0.0, src.height - 1.0)
    val x0 = floor(fx).toInt()
    val y0 = floor(fy).toInt()
    val x1 = minOf(src.width - 1, x0 + 1)
    val y1 = minOf(src.height - 1, y0 + 1)
    val ax = fx - x0
    val ay = fy - y0
    for (c in 0..3) {
        val shift = c * 8
        val top = channel(src[x0, y0], shift) * (1 - ax) + channel(src[x1, y0], shift) * ax
        val bottom = channel(src[x0, y1], shift) * (1 - ax) + channel(src[x1, y1], shift) * ax
        out[c] = top * (1 - ay) + bottom * ay
    }
}

/** Box filter over each source footprint if either axis shrinks, bilinear otherwise. */
internal fun resizeRegion(
    src: Raster, sx: Double, sy: Double, sw: Double, sh: Double, dw: Int, dh: Int,
): Raster {
    val kx = sw / dw
    val ky = sh / dh
    val pixels = IntArray(dw * dh)
    val px = DoubleArray(4)
    for (y in 0 until dh) {
        for (x in 0 until dw) {
            if (kx > 1 || ky > 1) {
                val y0 = sy + y * ky
                val y1 = y0 + ky
                val x0 = sx + x * kx
                val x1 = x0 + kx
                px.fill(0.0)
                var wsum = 0.0
                for (yy in floor(y0).toInt() until ceil(y1).toInt()) {
                    if (yy !in 0 until src.height) continue
                    val wy = minOf(y1, yy + 1.0) - maxOf(y0, yy.toDouble())
                    for (xx in floor(x0).toInt() until ceil(x1).toInt()) {
                        if (xx !in 0 until src.width) continue
                        val w = wy * (minOf(x1, xx + 1.0) - maxOf(x0, xx.toDouble()))
                        val pixel = src[xx, yy]
                        for (c in 0..3) px[c] += channel(pixel, c * 8) * w
                        wsum += w
                    }
                }
                if (wsum > 0) {
                    for (c in 0..3) px[c] /= wsum
                }
            } else {
                sample(src, sx + (x + 0.5) * kx, sy + (y + 0.5) * ky, px)
            }
            pixels[y * dw + x] = packed(px)
        }
    }
    return Raster(dw, dh, pixels)
}

/** Plain bilinear stretch, including for shrinking (the detector's detRGBA path). */
internal fun resizeBilinear(src: Raster, dw: Int, dh: Int): Raster {
    val kx = src.width.toDouble() / dw
    val ky = src.height.toDouble() / dh
    val px = DoubleArray(4)
    return Raster(dw, dh, IntArray(dw * dh) { i ->
        sample(src, (i % dw + 0.5) * kx, (i / dw + 0.5) * ky, px)
        packed(px)
    })
}

fun resize(src: Raster, width: Int, height: Int): Raster = resizeBilinear(src, width, height)

/** The strip path; stripRGBA is direct access to the resulting packed pixels. */
internal fun smoothResize(src: Raster, width: Int, height: Int): Raster =
    resizeRegion(src, 0.0, 0.0, src.width.toDouble(), src.height.toDouble(), width, height)

/** Math.round for positive dimensions, including values immediately below a half-integer. */
private fun roundDimension(value: Double): Int {
    val lower = floor(value)
    return maxOf(1, (if (value - lower >= 0.5) lower + 1 else lower).toInt())
}

internal data class Crop(val raster: Raster, val rotated: Boolean)
internal data class CropSize(val width: Int, val height: Int, val rotated: Boolean)

internal fun cropSize(quad: Quad): CropSize {
    val (p0, p1, p2, p3) = quad
    fun distance(a: Point, b: Point) = hypot(a.x - b.x, a.y - b.y)
    val w = maxOf(1, floor(maxOf(distance(p0, p1), distance(p2, p3))).toInt())
    val h = maxOf(1, floor(maxOf(distance(p0, p3), distance(p1, p2))).toInt())
    return if (h.toDouble() / w >= 1.5) CropSize(h, w, true) else CropSize(w, h, false)
}

/** Inverse affine crop using TL/TR/BL, with the Node reference's prefilter and hole fill. */
internal fun cropQuad(src: Raster, quad: Quad): Crop? {
    val (p0, p1, _, p3) = quad
    val ax = p1.x - p0.x
    val ay = p1.y - p0.y
    val bx = p3.x - p0.x
    val by = p3.y - p0.y
    if (abs(ax * by - bx * ay) < 1e-6) return null
    val size = cropSize(quad)
    val w = if (size.rotated) size.height else size.width
    val h = if (size.rotated) size.width else size.height
    val scale = maxOf(hypot(ax, ay) / w, hypot(bx, by) / h)
    val source = if (scale > 1.5) {
        smoothResize(src, roundDimension(src.width / scale), roundDimension(src.height / scale))
    } else src
    // The reference uses the width ratio on BOTH axes after pre-averaging.
    val f = if (source === src) 1.0 else source.width.toDouble() / src.width
    val px = DoubleArray(4)
    val sums = DoubleArray(3)
    var n = 0
    var holes = 0
    val pixels = IntArray(w * h) { i ->
        val fu = (i % w + 0.5) / w
        val fv = (i / w + 0.5) / h
        val x = (p0.x + fu * ax + fv * bx) * f
        val y = (p0.y + fu * ay + fv * by) * f
        sample(source, x, y, px)
        if (px[3] >= 254.5) {
            for (c in 0..2) sums[c] += px[c]
            n++
        } else holes++
        packed(px)
    }
    if (holes > 0 && n > 0) {
        for (c in 0..2) sums[c] /= n
        for (i in pixels.indices) {
            val a = channel(pixels[i], 24) / 255.0
            for (c in 0..2) px[c] = channel(pixels[i], c * 8) * a + sums[c] * (1 - a)
            px[3] = 255.0
            pixels[i] = packed(px)
        }
    }
    if (size.rotated) {
        val turned = IntArray(h * w) { i -> pixels[(i % h) * w + (w - 1 - i / h)] }
        return Crop(Raster(h, w, turned), true)
    }
    return Crop(Raster(w, h, pixels), false)
}

/** Copy one rectangular row at a time, like Uint8ClampedArray.subarray/set. */
private fun copyRect(src: Raster, sx: Int, sy: Int, sw: Int, sh: Int): Raster {
    val pixels = IntArray(sw * sh)
    fun index(i: Int): Int = if (i < 0) maxOf(0, src.pixels.size + i) else minOf(src.pixels.size, i)
    for (y in 0 until sh) {
        val start = (sy + y) * src.width + sx
        val from = index(start)
        val to = index(start + sw)
        if (to > from) src.pixels.copyInto(pixels, y * sw, from, to)
    }
    return Raster(sw, sh, pixels)
}

internal fun copyColumns(strip: Raster, from: Int, cw: Int): Raster =
    copyRect(strip, from, 0, cw, strip.height)

/** windowRGBA returns the packed pixels of a copied or resized strip region. */
internal fun windowRaster(strip: Raster, from: Int, pw: Int, cw: Int, h: Int = strip.height): Raster =
    if (pw == cw) copyColumns(strip, from, cw)
    else resizeRegion(strip, from.toDouble(), 0.0, pw.toDouble(), strip.height.toDouble(), cw, h)

internal fun cropScale(src: Raster, sx: Int, sy: Int, sw: Int, sh: Int, scale: Double): Raster =
    if (scale == 1.0) copyRect(src, sx, sy, sw, sh)
    else resizeRegion(src, sx.toDouble(), sy.toDouble(), sw.toDouble(), sh.toDouble(),
        roundDimension(sw * scale), roundDimension(sh * scale))
