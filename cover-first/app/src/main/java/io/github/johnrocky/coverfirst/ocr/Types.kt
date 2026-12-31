// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.coverfirst.ocr

data class Point(val x: Double, val y: Double)
typealias Quad = List<Point> // TL, TR, BR, BL

data class Box(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
    val width: Int get() = x1 - x0
    val centerY: Double get() = (y0.toDouble() + y1) / 2
    val height: Int get() = y1 - y0
}

data class DetBox(val quad: Quad, val score: Double)
data class Place(val x0: Int, val x1: Int)
data class ReadLine(
    val text: String, val confidence: Double, val box: Box,
    // Indexed like Finder spans. Both halves of a surrogate pair own the same pixels.
    val places: List<Place> = List(text.length) { Place(box.x0, box.x1) },
    val rotated: Boolean = false,
)
data class Page(val lines: List<ReadLine>, val detMs: Double, val recMs: Double) {
    val text: String get() = lines.joinToString("") { it.text + "\n" }
}

fun readingOrder(lines: List<ReadLine>): List<ReadLine> {
    val sorted = lines.sortedWith(compareBy({ it.box.centerY }, { it.box.x0 }))
    val rows = mutableListOf<MutableList<ReadLine>>()
    for (line in sorted) {
        val row = rows.lastOrNull()
        val first = row?.first()?.box
        if (row != null && first != null &&
            kotlin.math.abs(line.box.centerY - first.centerY) < 0.5 * minOf(line.box.height, first.height)
        ) {
            row.add(line)
        } else {
            rows.add(mutableListOf(line))
        }
    }
    return rows.sortedBy { row -> row.map { it.box.centerY }.average() }
        .flatMap { row -> row.sortedBy { it.box.x0 } }
}

internal fun Quad.boundingBox() = Box(
    jsRound(minOf { it.x }), jsRound(minOf { it.y }),
    jsRound(maxOf { it.x }), jsRound(maxOf { it.y }),
)
