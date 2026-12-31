package io.github.johnrocky.coverfirst.ocr

import kotlin.math.abs
import kotlin.math.roundToInt

internal fun tiles(width: Int, height: Int): List<Box> {
    val short = minOf(width, height)
    val long = maxOf(width, height)
    val limit = short * 6 / 5
    if (long <= limit) return listOf(Box(0, 0, width, height))
    val overlap = minOf((short + 4) / 5, limit - 1)
    val stride = limit - overlap
    val count = 1 + (long - limit + stride - 1) / stride
    // Prefer whole tens of pixels (1290 for a 1080-wide screen) when the same
    // number of tiles still fits with the required overlap.
    val minimum = overlap + (long - overlap + count - 1) / count
    val size = maxOf(minimum, limit / 10 * 10)
    return List(count) { i ->
        val start = (i.toDouble() * (long - size) / (count - 1)).roundToInt()
        if (height > width) Box(0, start, short, start + size)
        else Box(start, 0, start + size, short)
    }
}

internal fun ReadLine.fromTile(tile: Box) = copy(
    box = Box(box.x0 + tile.x0, box.y0 + tile.y0, box.x1 + tile.x0, box.y1 + tile.y0),
    places = places.map { Place(it.x0 + tile.x0, it.x1 + tile.x0) },
)

private fun sameLine(a: Box, b: Box): Boolean {
    val w = minOf(a.x1, b.x1) - maxOf(a.x0, b.x0)
    val h = minOf(a.y1, b.y1) - maxOf(a.y0, b.y0)
    return w > 0.6 * minOf(a.width, b.width) && h > 0.6 * minOf(a.height, b.height)
}

internal fun readTiles(width: Int, height: Int, read: (Box) -> List<ReadLine>): List<ReadLine> {
    val tiles = tiles(width, height)
    val kept = mutableListOf<Pair<Int, ReadLine>>()
    val fallback = mutableListOf<ReadLine>()
    fun center(b: Box) = if (height > width) b.centerY else (b.x0 + b.x1) / 2.0
    for ((index, tile) in tiles.withIndex()) {
        for (local in read(tile)) {
            val line = local.fromTile(tile)
            val mid = center(line.box)
            val owner = tiles.indices.minBy { abs(center(tiles[it]) - mid) }
            if (owner != index) {
                // Avoid losing a whole line if OCR jitter moves both detections across the seam.
                val b = line.box
                if ((tile.x0 == 0 || b.x0 > tile.x0) && (tile.x1 == width || b.x1 < tile.x1) &&
                    (tile.y0 == 0 || b.y0 > tile.y0) && (tile.y1 == height || b.y1 < tile.y1)
                ) fallback += line
                continue
            }
            val duplicate = kept.indexOfFirst { (i, other) -> i != index && sameLine(line.box, other.box) }
            if (duplicate < 0) kept += index to line
            else if (line.confidence > kept[duplicate].second.confidence) kept[duplicate] = index to line
        }
    }
    val lines = kept.mapTo(mutableListOf()) { it.second }
    for (line in fallback) if (lines.none { sameLine(it.box, line.box) }) lines += line
    return readingOrder(lines)
}
