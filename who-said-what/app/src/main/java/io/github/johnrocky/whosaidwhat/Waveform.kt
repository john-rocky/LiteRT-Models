package io.github.johnrocky.whosaidwhat

import kotlin.math.roundToLong

class Waveform internal constructor(private val samples: Long, private val fine: IntArray) {
    private val scale = fine.max().coerceAtLeast(1).toFloat()
    internal val bars = FloatArray(BARS) { bar ->
        var peak = 0
        val first = bar * PARTS
        for (i in first until first + PARTS) peak = maxOf(peak, fine[i])
        peak / scale
    }

    internal fun rows(
        pieces: List<VoicePiece>, rate: Int, peakAt: (Long, Long) -> Int,
    ): Map<Int, FloatArray> {
        val rows = mutableMapOf<Int, FloatArray>()
        for (piece in pieces) {
            val row = rows.getOrPut(piece.who) { FloatArray(BARS) }
            val from = (piece.start.toDouble() * rate).roundToLong().coerceIn(0, samples)
            val end = (piece.end.toDouble() * rate).roundToLong().coerceIn(from, samples)
            if (from == end) continue
            for (i in binAt(from)..binAt(end - 1)) {
                val a = edge(i)
                val b = edge(i + 1)
                if (a == b) continue
                // At a stretch boundary, the bin's loudest sample might belong to somebody else.
                val peak = if (a >= from && b <= end) fine[i] else peakAt(maxOf(a, from), minOf(b, end))
                val bar = i / PARTS
                row[bar] = maxOf(row[bar], peak / scale)
            }
        }
        return rows
    }

    private fun edge(bin: Int) = bin * samples / fine.size
    private fun binAt(frame: Long) = (((frame + 1) * fine.size - 1) / samples).toInt()

    internal companion object {
        private const val BARS = 160
        private const val PARTS = 32
        const val BINS = BARS * PARTS
    }
}
