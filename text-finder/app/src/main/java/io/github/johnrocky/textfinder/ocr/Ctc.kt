// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

data class CtcChar(val ch: String, val prob: Double, val t: Int)
data class CtcResult(val text: String, val score: Double, val chars: List<CtcChar>, val T: Int)

/** Greedy argmax, collapse repeats, drop blanks, average only emitted probabilities. */
fun ctcDecode(probs: FloatArray, T: Int, C: Int, chars: List<String>): CtcResult {
    require(C == chars.size && probs.size == T * C && C > 0)
    val text = StringBuilder()
    var prev = -1
    var sum = 0.0
    val out = mutableListOf<CtcChar>()
    for (t in 0 until T) {
        val off = t * C
        var best = 0
        var bv = probs[off]
        for (c in 1 until C) {
            val v = probs[off + c]
            if (v > bv) {
                bv = v
                best = c
            }
        }
        if (best != 0 && best != prev) {
            val ch = chars[best]
            text.append(ch)
            sum += bv
            out.add(CtcChar(ch, bv.toDouble(), t))
        }
        prev = best
    }
    return CtcResult(text.toString(), if (out.isEmpty()) 0.0 else sum / out.size, out, T)
}
