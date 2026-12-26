// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

import kotlin.math.ceil

interface Runners {
    fun det(nchw: FloatArray): FloatArray
    fun rec(width: Int, nchw: FloatArray): FloatArray
}

fun naturalWidth(width: Int, height: Int): Int = maxOf(1, ceil(REC_H * width.toDouble() / height).toInt())

/** A single window uses the smallest published width that fits (squash at 960). */
fun recognizerWidth(contentWidth: Int): Int = REC_WIDTHS.first { it >= minOf(MAX_REC_W, contentWidth) }

/** The TS prefetch prediction, for tall as well as horizontal lines. */
fun widthsFor(quad: Quad): List<Int> {
    val c = cropSize(quad)
    val nat = naturalWidth(c.width, c.height)
    return if (nat > MAX_REC_W) listOf(640, 960) else listOf(recognizerWidth(nat))
}

fun readPage(src: Raster, run: Runners, chars: List<String>): Page {
    val t0 = nowMs()
    val prob = run.det(detPreprocess(src))
    val detMs = nowMs() - t0
    val sx = DET_SIZE.toDouble() / src.width
    val sy = DET_SIZE.toDouble() / src.height
    val quads = dbPostprocess(prob, DET_SIZE, DET_SIZE).map { box ->
        box.quad.map { p ->
            Point(
                jsRound(p.x / sx).coerceIn(0, src.width).toDouble(),
                jsRound(p.y / sy).coerceIn(0, src.height).toDouble(),
            )
        }
    }
    val lines = mutableListOf<ReadLine>()
    var recMs = 0.0
    for (quad in quads) {
        val crop = cropQuad(src, quad) ?: continue
        val result = readCrop(crop.raster, run, chars)
        recMs += result.recMs
        if (result.text.all(::isJsWhitespace) || result.score < MIN_SCORE) continue
        lines.add(ReadLine(result.text, result.score * 100, quad.boundingBox()))
    }
    return Page(readingOrder(lines), detMs, recMs)
}

private data class CropResult(val text: String, val score: Double, val recMs: Double)

private fun readCrop(crop: Raster, run: Runners, chars: List<String>): CropResult {
    val nat = naturalWidth(crop.width, crop.height)
    val strip = smoothResize(crop, nat, REC_H)
    val pieces = if (nat > MAX_REC_W) {
        splitByInk(columnInkProfile(strip).profile, nat, maxW = 870, squashLimit = MAX_REC_W.toDouble())
    } else {
        listOf(InkPiece(0, nat, false))
    }
    val text = StringBuilder()
    var scoreSum = 0.0
    var scoreN = 0
    var recMs = 0.0
    var prev: String? = null
    for (pc in pieces) {
        val pw = pc.to - pc.from
        if (pw < 2) continue
        val cw = minOf(MAX_REC_W, pw)
        val width = recognizerWidth(cw)
        val nchw = recPreprocess(windowRaster(strip, pc.from, pw, cw), width)
        val t0 = nowMs()
        val out = run.rec(width, nchw)
        recMs += nowMs() - t0
        require(out.size % chars.size == 0) { "Unexpected recognizer output size: ${out.size}" }
        val d = ctcDecode(out, out.size / chars.size, chars.size, chars)
        if (prev != null && d.text.isNotEmpty()) text.append(windowSeparator(prev, d.text, pc.midWord))
        text.append(d.text)
        if (d.text.isNotEmpty()) {
            prev = d.text
            scoreSum += d.score
            scoreN++
        }
    }
    // The TS uses the mean of nonempty window scores, without weighting by token count.
    return CropResult(text.toString(), if (scoreN > 0) scoreSum / scoreN else 0.0, recMs)
}

// The whitespace set used by ECMAScript String.trim, including BOM and line terminators.
private fun isJsWhitespace(c: Char): Boolean =
    c in '\u0009'..'\u000D' || c == ' ' || c == '\u00A0' || c == '\u1680' ||
        c in '\u2000'..'\u200A' || c == '\u2028' || c == '\u2029' ||
        c == '\u202F' || c == '\u205F' || c == '\u3000' || c == '\uFEFF'
