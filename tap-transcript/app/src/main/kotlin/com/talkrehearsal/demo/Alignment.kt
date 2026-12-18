/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.talkrehearsal.demo

import org.json.JSONObject
import java.text.Normalizer
import java.util.Locale

internal data class Target(val text: String, val ids: List<Int>)
internal data class Word(val text: String, val start: Double?, val end: Double?) {
    fun shifted(seconds: Double) = Word(text, start?.plus(seconds), end?.plus(seconds))
}

/** English alignment tokenizer. The asset contains the original BPE ids and ordered merge pairs. */
internal class EnglishTokenizer(json: String) {
    private val vocab = HashMap<String, Int>()
    private val ranks = HashMap<Pair<String, String>, Int>()
    private val spaces = Regex("[\\s\\p{Z}▁]+")
    private val decimal = Regex("(?<=[\\p{Nd}\\p{No}])٫(?=[\\p{Nd}\\p{No}])")
    private val punctuation = Regex(
        "[[\\p{C}\\p{P}\\p{S}]&&[^.]]|\\.(?![\\p{Nd}\\p{No}])|(?<![\\p{Nd}\\p{No}])\\."
    )

    init {
        val data = JSONObject(json)
        val ids = data.getJSONObject("vocab")
        for (piece in ids.keys()) vocab[piece] = ids.getInt(piece)
        require(vocab["▁"] == Ctc.BLANK)
        val merges = data.getJSONArray("merges")
        repeat(merges.length()) { rank ->
            val pair = merges.getJSONArray(rank)
            ranks[pair.getString(0) to pair.getString(1)] = rank
        }
    }

    fun targets(text: String): List<Target> =
        Normalizer.normalize(text, Normalizer.Form.NFKC).split(spaces)
            .filter(String::isNotEmpty).map { Target(it, encode(it)) }

    private fun encode(word: String): List<Int> {
        val normalized = word.lowercase(Locale.ROOT).replace("ß", "ss").replace("ς", "σ")
            .replace(decimal, ".").replace(punctuation, "")
        if (normalized.isEmpty()) return emptyList()
        val pieces = mutableListOf("▁")
        var offset = 0
        while (offset < normalized.length) {
            val cp = normalized.codePointAt(offset)
            val piece = String(Character.toChars(cp))
            if (piece in vocab) pieces.add(piece)
            else for (b in piece.toByteArray()) pieces.add("<0x%02X>".format(Locale.ROOT, b.toInt() and 255))
            offset += Character.charCount(cp)
        }
        // Recompute only within a word. The leftmost pair wins a rank tie.
        while (pieces.size > 1) {
            var best = Int.MAX_VALUE
            var index = -1
            for (i in 1 until pieces.size) {
                val rank = ranks[pieces[i - 1] to pieces[i]] ?: continue
                if (rank < best) {
                    best = rank
                    index = i - 1
                }
            }
            if (index < 0) break
            pieces[index] = pieces[index] + pieces.removeAt(index + 1)
        }
        return pieces.map(vocab::getValue).filter { it != Ctc.BLANK }
    }
}

internal object Ctc {
    const val CLASSES = 14965
    const val BLANK = CLASSES - 1

    /** Frame counts are 10 ms mel frames. Only target columns and the blank are read. */
    fun align(targets: List<Target>, frames: Int, score: (Int, Int) -> Float): List<Word> {
        require(frames in 0..3000)
        val words = targets.filter { it.ids.isNotEmpty() }
        if (words.isEmpty()) return emptyList()
        val labels = words.flatMap { it.ids }
        val available = (frames + 7) / 8
        val needed = labels.size + (1 until labels.size).count { labels[it] == labels[it - 1] }
        if (needed > 2 * available) return words.map { Word(it.text, null, null) }
        val parts = if (needed > available) 2 else 1
        val states = IntArray(2 * labels.size + 1) { if (it % 2 == 0) BLANK else labels[it / 2] }
        val trace = Array(available * parts) { ByteArray(states.size) }
        var prev = FloatArray(states.size) { Float.NEGATIVE_INFINITY }
        var next = FloatArray(states.size)
        prev[0] = 0f
        for (t in trace.indices) {
            for (s in states.indices) {
                var from = s
                if (s > 0 && prev[s - 1] > prev[from]) from = s - 1
                if (s >= 2 && states[s] != BLANK && states[s] != states[s - 2] && prev[s - 2] > prev[from]) {
                    from = s - 2
                }
                next[s] = prev[from] + score(t / parts, states[s])
                trace[t][s] = (s - from).toByte()
            }
            val tmp = prev
            prev = next
            next = tmp
        }
        val last = states.lastIndex
        var state = if (prev[last] > prev[last - 1]) last else last - 1
        val start = IntArray(labels.size)
        val end = IntArray(labels.size)
        for (t in trace.indices.reversed()) {
            if (state % 2 != 0) {
                val label = state / 2
                start[label] = t
                if (end[label] == 0) end[label] = t + 1
            }
            state -= trace[t][state].toInt()
        }
        val step = 8 / parts
        var offset = 0
        return words.map {
            val first = start[offset] * step
            offset += it.ids.size
            Word(it.text, first / 100.0, minOf(frames, end[offset - 1] * step) / 100.0)
        }
    }
}
