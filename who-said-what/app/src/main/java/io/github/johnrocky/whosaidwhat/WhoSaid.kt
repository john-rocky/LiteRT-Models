package io.github.johnrocky.whosaidwhat

import io.github.johnrocky.whosaidwhat.people.Activity
import io.github.johnrocky.whosaidwhat.people.Activity.Companion.FRAMES_PER_SECOND
import io.github.johnrocky.whosaidwhat.people.Activity.Companion.MAX_PEOPLE
import kotlin.math.ln
import kotlin.math.roundToInt

// These numbers were chosen on three real meetings and checked on four others: HOW_IT_WORKS.md.

/** The speech model writes a word some tenths of a second after it was said: how much earlier it began and ended. */
private const val BEGAN = 0.48f
private const val ENDED = 0.08f

/** What a change of person costs, how much less after the end of a sentence, and how much less for a second of silence. */
private const val CHANGE = 1.0
private const val SENTENCE = 0.5
private const val SILENCE = 8.0
private const val LEAST = 0.05

/** How sure the model has to be of nobody: keeps one frame without any voice from deciding. */
private const val FLOOR = 0.05

/**
 * The person of every word. Where one person stops and another begins, the two models do not agree to the tenth of a second, so
 * the word next to a change easily falls to the wrong one. Therefore all words are settled together: a word costs more the less
 * its person is heard while it is said, a change of person costs too, least after a sentence or a pause, and the cheapest way
 * through the recording wins.
 */
fun whoSaid(words: List<Word>, activity: Activity): IntArray {
    val cost = DoubleArray(MAX_PEOPLE)
    val before = Array(words.size) { IntArray(MAX_PEOPLE) }
    for ((i, word) in words.withIndex()) {
        val cheapest = cost.indices.minBy { cost[it] }
        val changed = cost[cheapest] + if (i == 0) 0.0 else change(words[i - 1], word)
        val from = ((word.start - BEGAN) * FRAMES_PER_SECOND).roundToInt()
        val to = maxOf(from + 1, ((word.end - ENDED) * FRAMES_PER_SECOND).roundToInt())
        for (who in 0 until MAX_PEOPLE) {
            if (cost[who] <= changed) before[i][who] = who else {
                before[i][who] = cheapest
                cost[who] = changed
            }
            val heard = (from until to).sumOf { activity.at(it, who) } / (255.0 * (to - from))
            cost[who] -= ln(FLOOR + heard)
        }
    }
    val people = IntArray(words.size)
    var who = cost.indices.minBy { cost[it] }
    for (i in words.indices.reversed()) {
        people[i] = who
        who = before[i][who]
    }
    return people
}

private fun change(last: Word, next: Word): Double {
    val sentence = if (endsSentence(last)) SENTENCE else 0.0
    return maxOf(LEAST, CHANGE - sentence - SILENCE * (next.start - last.end).coerceIn(0f, 1f))
}
