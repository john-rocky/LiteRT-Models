package com.talkrehearsal.demo

/** Splits audio longer than the model's 30-second window into pieces the model can take one at a time. */
internal object Chunks {
    const val PIECE = RATE * 30
    private const val EARLIEST = RATE * 20
    private const val WINDOW = RATE / 5

    /**
     * Piece boundaries in samples, first 0 and last pcm.size. Each piece is at most 30 s; a piece that must end
     * early ends in the quietest 0.2 s between 20 s and 30 s into it, so a cut rarely falls inside a word.
     */
    fun boundaries(pcm: FloatArray): IntArray {
        val cuts = mutableListOf(0)
        var start = 0
        val step = WINDOW / 2
        while (pcm.size - start > PIECE) {
            val lo = start + EARLIEST
            val hi = start + PIECE - WINDOW
            var best = lo
            var bestEnergy = Double.MAX_VALUE
            var i = lo
            while (i < hi) {
                var sum = 0.0
                for (j in i until i + WINDOW) { val v = pcm[j].toDouble(); sum += v * v }
                if (sum < bestEnergy) { bestEnergy = sum; best = i }
                i += step
            }
            start = best + step
            cuts += start
        }
        cuts += pcm.size
        return cuts.toIntArray()
    }
}
