package io.github.johnrocky.coverfirst

import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.ocr.Box
import io.github.johnrocky.coverfirst.ocr.Place
import io.github.johnrocky.coverfirst.ocr.Raster
import io.github.johnrocky.coverfirst.ocr.ReadLine
import io.github.johnrocky.coverfirst.ocr.columnInkProfile
import kotlin.math.abs
import kotlin.math.roundToInt

internal data class Word(val line: Int, val start: Int, val end: Int, val box: Box)
internal data class Bar(val box: Box, val words: IntRange)

private val wordPattern = Regex("[^\\s\\p{Z}\\u0085\\uFEFF]+")

// A recognizer space need not sit exactly in a blank column. Prefer a wide
// nearby gap over a narrow one inside a letter. Coordinates here are half-open.
private fun blank(
    profile: FloatArray, low: Float, origin: Int, expected: Int, left: Int, right: Int,
): Place? {
    var x = left
    var best: Place? = null
    var score = Double.NEGATIVE_INFINITY
    while (x < right) {
        if (profile[x - origin] > low) {
            x++
            continue
        }
        val start = x++
        while (x < right && profile[x - origin] <= low) x++
        val distance = abs(expected - (start + x) * 0.5)
        val value = x - start - 0.8 * distance
        if (value > score) {
            best = Place(start, x)
            score = value
        }
    }
    // With no contrast, or only a distant sliver between letters, cover through
    // the estimated space instead of cutting into a word.
    return best?.takeIf { score > 0 && (it.x0 > left || it.x1 < right) }
}

internal fun locateWords(
    lines: List<ReadLine>, width: Int, height: Int, pixels: (Box) -> Raster,
): List<Word> = buildList {
    var offset = 0
    for ((index, line) in lines.withIndex()) {
        val b = line.box
        val base = offset
        offset += line.text.length + 1
        if (b.width <= 0 || b.height <= 0) continue
        val ranges = if (line.rotated) listOf(line.text.indices)
        else wordPattern.findAll(line.text).map { it.range }.toList()
        if (ranges.isEmpty()) continue
        val profile = if (ranges.size > 1) columnInkProfile(pixels(b)).profile else FloatArray(0)
        val low = maxOf(12f, (profile.maxOrNull() ?: 0f) * 0.06f)
        var left = maxOf(0, b.x0 - 6)
        for ((i, range) in ranges.withIndex()) {
            var right = minOf(width, b.x1 + 6)
            var nextLeft = right
            if (i < ranges.lastIndex) {
                val next = ranges[i + 1]
                val endX = line.places[range.last].x1
                val startX = line.places[next.first].x0
                val mid = (endX + startX) / 2
                val radius = maxOf(4, b.height / 2, (startX - endX) / 2)
                val from = maxOf(mid - radius, (line.places[range.first].x0 + endX) / 2)
                val until = minOf(mid + radius, (line.places[next.last].x1 + startX + 1) / 2)
                val gap = blank(profile, low, b.x0, mid, from, until)
                // Grow to the last stroke, then pad only as far as the adjacent word permits.
                right = if (gap == null) mid + 6 else minOf(gap.x0 + 6, gap.x1)
                nextLeft = if (gap == null) mid - 6 else maxOf(gap.x1 - 6, gap.x0)
            }
            val box = Box(left, maxOf(0, b.y0 - 4), minOf(width, maxOf(left + 1, right)), minOf(height, b.y1 + 4))
            add(Word(index, base + range.first, base + range.last + 1, box))
            left = maxOf(0, nextLeft)
        }
    }
}

private fun Box.contains(x: Float, y: Float) = x >= x0 && x < x1 && y >= y0 && y < y1

internal class CoverSelection(private val words: List<Word>, spans: List<Span>) {
    private val covered = BooleanArray(words.size) { i ->
        spans.any { it.start < it.end && it.start < words[i].end && it.end > words[i].start }
    }

    fun bars(): List<Bar> = buildList {
        var i = 0
        while (i < words.size) {
            val first = i++
            if (!covered[first]) continue
            var box = words[first].box
            while (i < words.size && covered[i] && words[i].line == words[first].line) {
                val b = words[i++].box
                box = Box(minOf(box.x0, b.x0), minOf(box.y0, b.y0), maxOf(box.x1, b.x1), maxOf(box.y1, b.y1))
            }
            add(Bar(box, first until i))
        }
    }.sortedWith(compareBy({ it.box.y0 }, { it.box.x0 }))

    // What was covered on a line before the person added all of it: taking that bar off brings this back.
    private val before = mutableMapOf<Int, List<Int>>()

    fun tap(x: Float, y: Float) {
        val bar = bars().firstOrNull { it.box.contains(x, y) }
        if (bar != null) {
            val kept = before.remove(words[bar.words.first].line).orEmpty()
            for (i in bar.words) covered[i] = i in kept
        } else {
            val line = words.firstOrNull { it.box.contains(x, y) }?.line ?: return
            val all = words.indices.filter { words[it].line == line }
            before[line] = all.filter { covered[it] }
            for (i in all) covered[i] = true
        }
    }
}

// Paint opaque ARGB directly into the export rows. The preview and input stay untouched.
internal fun paintBars(row: IntArray, y: Int, bars: List<Box>) {
    for (b in bars) if (y in b.y0 until b.y1) row.fill(0xff000000.toInt(), b.x0, b.x1)
}

/** After covering, the bars on the screen turn see-through once, so the person can read what is under them. */
internal const val PEEK_MS = 2200L
private const val FADE_MS = 500f

/** How dark the bars on the screen are at this moment of the look: 255 is solid. The shared picture never uses this. */
internal fun peekAlpha(ms: Long): Int {
    val open = minOf(ms / FADE_MS, (PEEK_MS - ms) / FADE_MS).coerceIn(0f, 1f)
    return (255 - 195 * open * open * (3 - 2 * open)).roundToInt()
}

internal enum class CountText { NONE, ONE, MANY }
internal fun countText(count: Int) = when (count) {
    0 -> CountText.NONE
    1 -> CountText.ONE
    else -> CountText.MANY
}
