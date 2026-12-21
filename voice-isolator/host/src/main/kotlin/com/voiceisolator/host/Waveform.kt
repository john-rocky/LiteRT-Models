package com.voiceisolator.host

import java.io.File
import kotlin.math.abs

/** Raw extrema for equally spaced time columns, with one full-scale value for the whole mix. */
class Waveform private constructor(val tracks: List<Columns>, val peak: Float) {
    class Columns(width: Int) {
        val min = FloatArray(width)
        val max = FloatArray(width)
    }

    companion object {
        fun reduce(signals: List<FloatArray>, width: Int): Waveform = reduce(signals.asSequence(), width)

        /** Load one track at a time. Only the columns survive each iteration. */
        fun fromFiles(files: List<File>, width: Int): Waveform =
            reduce(files.asSequence().map { Audio.read(it).mono }, width)

        private fun reduce(signals: Sequence<FloatArray>, width: Int): Waveform {
            require(width > 0)
            var length: Int? = null
            var peak = 0f
            val tracks = signals.map { samples ->
                val size = samples.size
                require(size > 0 && (length == null || length == size))
                length = size
                val columns = Columns(width)
                for (x in 0 until width) {
                    val start = (x.toLong() * size / width).toInt()
                    val end = ((x + 1L) * size / width).toInt()
                    // For a clip shorter than the display, repeat the nearest available sample.
                    var low = samples[start]
                    var high = low
                    for (i in start + 1 until end) {
                        low = minOf(low, samples[i])
                        high = maxOf(high, samples[i])
                    }
                    columns.min[x] = low
                    columns.max[x] = high
                    peak = maxOf(peak, abs(low), abs(high))
                }
                columns
            }.toList()
            require(tracks.isNotEmpty())
            return Waveform(tracks, if (peak == 0f) 1f else peak)
        }
    }
}
