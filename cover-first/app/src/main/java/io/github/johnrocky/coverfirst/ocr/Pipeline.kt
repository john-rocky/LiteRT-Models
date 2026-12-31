// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.coverfirst.ocr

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
        val box = quad.boundingBox()
        val places = characterPlaces(result.centers, box, crop.rotated)
        lines.add(ReadLine(result.text, result.score * 100, box, places, crop.rotated))
    }
    return Page(readingOrder(lines), detMs, recMs)
}

private data class CropResult(
    val text: String, val score: Double, val recMs: Double, val centers: List<Double>,
)

// Undo right padding and any horizontal squash before placing a step back on the full strip.
internal fun windowCenters(
    result: CtcResult, piece: InkPiece, inputWidth: Int, stripWidth: Int, separator: String,
): List<Double> = buildList {
    val length = piece.to - piece.from
    val content = minOf(length, MAX_REC_W)
    repeat(separator.length) { add(piece.from.toDouble() / stripWidth) }
    for (c in result.chars) {
        val fraction = ((c.t + 0.5) * inputWidth / result.T / content).coerceAtMost(1.0)
        repeat(c.ch.length) { add((piece.from + fraction * length) / stripWidth) }
    }
}

internal fun characterPlaces(centers: List<Double>, box: Box, rotated: Boolean): List<Place> {
    if (rotated) return List(centers.size) { Place(box.x0, box.x1) }
    fun edge(i: Int) = when (i) {
        0 -> box.x0
        centers.size -> box.x1
        else -> box.x0 + jsRound((centers[i - 1] + centers[i]) * 0.5 * box.width)
    }
    return buildList {
        var i = 0
        while (i < centers.size) {
            var end = i + 1
            while (end < centers.size && centers[i] == centers[end]) end++
            val place = Place(edge(i), edge(end))
            repeat(end - i) { add(place) }
            i = end
        }
    }
}

private fun readCrop(crop: Raster, run: Runners, chars: List<String>): CropResult {
    val nat = naturalWidth(crop.width, crop.height)
    val strip = smoothResize(crop, nat, REC_H)
    val pieces = if (nat > MAX_REC_W) {
        splitByInk(columnInkProfile(strip).profile, nat, maxW = 870, squashLimit = MAX_REC_W.toDouble())
    } else {
        listOf(InkPiece(0, nat, false))
    }
    val text = StringBuilder()
    val centers = mutableListOf<Double>()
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
        val separator = if (prev != null && d.text.isNotEmpty()) windowSeparator(prev, d.text, pc.midWord) else ""
        centers += windowCenters(d, pc, width, nat, separator)
        text.append(separator)
        text.append(d.text)
        if (d.text.isNotEmpty()) {
            prev = d.text
            scoreSum += d.score
            scoreN++
        }
    }
    // The TS uses the mean of nonempty window scores, without weighting by token count.
    return CropResult(text.toString(), if (scoreN > 0) scoreSum / scoreN else 0.0, recMs, centers)
}

// The whitespace set used by ECMAScript String.trim, including BOM and line terminators.
private fun isJsWhitespace(c: Char): Boolean =
    c in '\u0009'..'\u000D' || c == ' ' || c == '\u00A0' || c == '\u1680' ||
        c in '\u2000'..'\u200A' || c == '\u2028' || c == '\u2029' ||
        c == '\u202F' || c == '\u205F' || c == '\u3000' || c == '\uFEFF'
