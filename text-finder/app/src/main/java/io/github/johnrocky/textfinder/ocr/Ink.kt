// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0.
// https://www.apache.org/licenses/LICENSE-2.0
// Ported from litert-ocr (itself adapted from the LiteRT web demo).
package io.github.johnrocky.textfinder.ocr

import kotlin.math.abs
import kotlin.math.floor

data class InkProfile(val profile: FloatArray, val bg: IntArray)
data class InkPiece(val from: Int, val to: Int, val midWord: Boolean)

fun columnInkProfile(strip: Raster): InkProfile {
    val w = strip.width
    val h = strip.height
    var br = 0.0
    var bg = 0.0
    var bb = 0.0
    var n = 0
    for ((cx, cy) in listOf(0 to 0, (w - 1) to 0, 0 to (h - 1), (w - 1) to (h - 1))) {
        for (d in 0..2) {
            val x = (cx + if (cx == 0) d else -d).coerceIn(0, w - 1)
            val pixel = strip[x, cy]
            br += channel(pixel, 16)
            bg += channel(pixel, 8)
            bb += channel(pixel, 0)
            n++
        }
    }
    br /= n
    bg /= n
    bb /= n
    val profile = FloatArray(w)
    for (x in 0 until w) {
        var m = 0.0
        for (y in 0 until h) {
            val pixel = strip[x, y]
            val d = abs(channel(pixel, 16) - br) + abs(channel(pixel, 8) - bg) + abs(channel(pixel, 0) - bb)
            m = maxOf(m, d)
        }
        profile[x] = m.toFloat()
    }
    return InkProfile(profile, intArrayOf(jsRound(br), jsRound(bg), jsRound(bb)))
}

fun splitByInk(
    profile: FloatArray, lw: Int,
    maxW: Int = 320, squashLimit: Double = 320 * 2.2,
    gapFrac: Double = 0.06, wordGap: Double = REC_H * 0.15,
): List<InkPiece> {
    require(profile.size == lw)
    if (lw <= maxW) return listOf(InkPiece(0, lw, false))
    var peak = 0.0
    for (v in profile) if (v > peak) peak = v.toDouble()
    val low = maxOf(12.0, peak * gapFrac)

    fun isLow(x: Int) = x in profile.indices && profile[x].toDouble() <= low

    fun runWidth(x: Int): Int {
        if (!isLow(x)) return 0
        var a = x
        var b = x
        while (a > 0 && isLow(a - 1)) a--
        while (b < lw - 1 && isLow(b + 1)) b++
        return b - a + 1
    }

    fun widestRun(a: Int, b: Int): Int? {
        var bestRunStart = -1
        var bestRunLen = 0
        var runStart = -1
        for (x in a..b + 1) {
            val inRun = x <= b && isLow(x)
            if (inRun && runStart < 0) runStart = x
            if (!inRun && runStart >= 0) {
                if (x - runStart > bestRunLen) {
                    bestRunLen = x - runStart
                    bestRunStart = runStart
                }
                runStart = -1
            }
        }
        return if (bestRunLen >= 2) bestRunStart + (bestRunLen shr 1) else null
    }

    val pieces = mutableListOf<InkPiece>()
    var start = 0
    var midWord = false
    while (true) {
        val remaining = lw - start
        if (remaining <= squashLimit) {
            pieces.add(InkPiece(start, lw, midWord))
            break
        }
        var cut = widestRun(start + jsRound(maxW * 0.55), start + maxW)
        if (cut == null || runWidth(cut) < wordGap) {
            val past = widestRun(start + maxW + 1, minOf(lw - 1, start + jsRound(maxW * 1.1)))
            if (past != null && runWidth(past) >= wordGap) cut = past
        }
        if (cut != null) {
            pieces.add(InkPiece(start, cut, midWord))
            midWord = runWidth(cut) < wordGap
            start = cut
        } else {
            var end = minOf(lw, start + floor(squashLimit).toInt())
            for (x in end downTo start + maxW) {
                if (isLow(x)) {
                    end = x
                    break
                }
            }
            pieces.add(InkPiece(start, end, midWord))
            midWord = runWidth(end) < wordGap
            start = end
        }
        if (start >= lw - 2) break
    }
    return pieces
}

private val CJK_EDGE = Regex("[぀-ヿ㐀-䶿一-鿿。、!?」』)]$|^[぀-ヿ㐀-䶿一-鿿「『(]")

fun windowSeparator(before: String, after: String, midWord: Boolean): String =
    if (midWord || CJK_EDGE.containsMatchIn(before.takeLast(1)) || CJK_EDGE.containsMatchIn(after.take(1))) "" else " "
