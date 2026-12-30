package com.tinyasrlive

import kotlin.math.*

/**
 * Text while you speak. The model hears the open sentence again from its start whenever there is new sound,
 * and a sentence is fixed once it is over. The rules follow the live session of the TinyASR library.
 */
internal class Live(private val asr: TinyAsr, private val language: Int, private val beam: Int = TinyAsr.BEAM) {
    // The open sound. Sample 0 is at time [origin]; [mel] holds the log-mel frames that no longer change.
    private var sound = FloatArray(30 * Mel.RATE)
    private var size = 0
    private var origin = 0.0
    private var mel = FloatArray(3100 * Mel.BINS)
    private var known = 0

    private var opened = 0.0
    private var context = 0.0
    private var open = listOf<TinyAsr.Word>()
    private var ends = listOf<Pair<Double, String>>()
    private val fixed = StringBuilder()

    val now get() = origin + size.toDouble() / Mel.RATE
    val done get() = fixed.toString().trim()
    val draft get() = open.joinToString("") { it.text }

    fun add(x: FloatArray, n: Int = x.size) {
        if (size + n > sound.size) sound = sound.copyOf(2 * (size + n))
        x.copyInto(sound, size, 0, n)
        size += n
    }

    /** Hears the open part. Call it after [add]; it takes as long as one run of the model. */
    fun hear() {
        if (size < Mel.RATE / 5) return
        val count = min(asr.frames(size), asr.longest)
        val tokens = asr.recognize(count, language, beam) { features(it, count) }
        open = asr.words(tokens, language, origin).filter { it.start in opened - 0.02..now + LATE }
        val before = ends
        ends = open.filter { it.endsSentence }.map { it.end to it.text }

        if (open.isEmpty()) {
            if (now - opened > 2) fix(0, now - 1, 0.0) // nothing said: keep one second
            return
        }
        for (j in open.size - 2 downTo 0) {
            val w = open[j]
            if ((w.end to w.text) !in ends) continue
            val sure = before.any { (end, text) -> abs(end - w.end) < 0.12 && text == w.text }
            if (now - w.end >= SURE && sure) fix(j + 1, (w.end + open[j + 1].start) / 2, 1.0)
            return
        }
        if (now - open.last().end >= QUIET) {
            fix(open.size, now - 0.4, 0.0)
        } else if (now - origin > LONGEST && open.size > 1) {
            val j = (0 until open.size - 1).maxBy { open[it + 1].start - open[it].end }
            fix(j + 1, (open[j].end + open[j + 1].start) / 2, 4.0)
        }
    }

    /** Log-mel frames of the open sound: only the new ones are computed. */
    private fun features(out: FloatArray, count: Int) {
        val whole = min(count, max(0, (size - 280) / Mel.HOP)) // these frames lie in the sound and no longer change
        if (mel.size < whole * Mel.BINS) mel = mel.copyOf(2 * whole * Mel.BINS)
        while (known < whole) {
            Mel.frame(sound, 0, size, known, mel, known * Mel.BINS)
            known++
        }
        mel.copyInto(out, 0, 0, whole * Mel.BINS)
        for (k in whole until count) {
            if (k * Mel.HOP - 120 < size) Mel.frame(sound, 0, size, k, out, k * Mel.BINS)
            else out.fill(Mel.SILENCE, k * Mel.BINS, (k + 1) * Mel.BINS)
        }
    }

    /** Fixes everything that is still open. */
    fun finish() {
        hear()
        fix(open.size, now, 0.0)
    }

    /** Fixes the first [n] words, goes on at the time [cut], and keeps [keep] seconds before it for the model. */
    private fun fix(n: Int, cut: Double, keep: Double) {
        for (w in open.take(n)) fixed.append(w.text)
        open = open.drop(n)
        opened = max(cut, opened)
        context = keep
        val drop = ((max(opened - context, origin) - origin) * Mel.RATE / Mel.HOP).roundToInt().coerceIn(0, size / Mel.HOP)
        if (drop == 0) return
        sound.copyInto(sound, 0, drop * Mel.HOP, size)
        size -= drop * Mel.HOP
        origin += drop * Mel.HOP / Mel.RATE.toDouble()
        known = 0 // frame 0 mirrors the new start; the rest is quick to do again
    }

    companion object {
        const val STEP = 5120 // hear again after 0.32 s of new sound
        private const val SURE = 1.5 // seconds after the end of a sentence before it is fixed
        private const val QUIET = 1.2 // seconds without a word that end a sentence
        private const val LONGEST = 15.0 // a longer open part is cut at its longest pause
        private const val LATE = 0.1 // the model can write a short word for the silence behind the sound; later words than this are left out
    }
}
