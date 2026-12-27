package io.github.johnrocky.whosaidwhat

/** One written word with the time it was said, in seconds, and the number of the person who said it. */
data class Word(val text: String, val start: Float, val end: Float, val who: Int)

/** Words that one person said without anybody else in between: words[first..last]. A long speech is several of them. */
class Turn(val who: Int, val first: Int, val last: Int)

data class VoicePiece(val start: Float, val end: Float, val who: Int)

/** A finished transcript. The sound it was made from is kept next to it as [id].wav. */
class Transcript(
    val id: String,
    val title: String,
    val made: Long,
    val seconds: Float,
    val words: List<Word>,
    val names: Map<Int, String>,
    val pieces: List<VoicePiece>? = null,
) {
    fun nameOf(who: Int): String = names[who] ?: "Speaker ${who + 1}"

    val turns: List<Turn> by lazy { turnsOf(words) }
    val voicePieces: List<VoicePiece> by lazy {
        val stored = pieces.orEmpty()
        val heard = stored.map { it.who }.toSet()
        val missing = turns.filter { it.who !in heard }
            .map { VoicePiece(words[it.first].start, words[it.last].end, it.who) }
        (stored + missing).sortedBy { it.start }
    }

    /** One line for each turn, "Name: what they said". */
    fun asText(): String = turns.joinToString("\n") { t -> nameOf(t.who) + ": " + said(words, t) }
}

internal fun moveVoice(
    pieces: List<VoicePiece>, words: List<Word>, turn: Turn, who: Int, seconds: Float,
): List<VoicePiece> {
    val start = words[turn.first].start
    val end = words[turn.last].end
    val before = (turn.first - 1 downTo 0).firstOrNull { words[it].who == turn.who }
    val after = (turn.last + 1 until words.size).firstOrNull { words[it].who == turn.who }
    val left = before?.let { (words[it].end + start) / 2 } ?: 0f
    val right = after?.let { (end + words[it].start) / 2 } ?: seconds

    val moved = mutableListOf<VoicePiece>()
    fun add(start: Float, end: Float, who: Int) {
        if (end >= start + 0.05f) moved += VoicePiece(start, end, who)
    }

    for (p in pieces) {
        if (p.who != turn.who || p.end <= left || p.start >= right || left >= right) {
            add(p.start, p.end, p.who)
        } else {
            add(p.start, left, p.who)
            add(maxOf(p.start, left), minOf(p.end, right), who)
            add(right, p.end, p.who)
        }
    }
    if (moved.none { it.who == who && it.start < end && it.end > start }) add(start, end, who)
    return moved.sortedBy { it.start }
}

/** What was said in one turn. It begins with a capital letter: the speech model does not know that somebody else speaks. */
fun said(words: List<Word>, turn: Turn): String =
    (turn.first..turn.last).joinToString(" ") { words[it].text }.replaceFirstChar { it.uppercase() }

fun turnsOf(words: List<Word>): List<Turn> {
    val turns = mutableListOf<Turn>()
    var first = 0
    for (i in 1..words.size) if (i == words.size || words[i].who != words[first].who || i - first >= PARAGRAPH && endsSentence(words[i - 1])) {
        if (first < words.size) turns += Turn(words[first].who, first, i - 1)
        first = i
    }
    return turns
}

/** After so many words the next sentence begins a new paragraph: an hour of one voice would be one block of text otherwise. */
private const val PARAGRAPH = 80

fun endsSentence(word: Word) = word.text.trimEnd('"', '\'', ')').lastOrNull() in SENTENCE_ENDS

private val SENTENCE_ENDS = setOf('.', '?', '!')
