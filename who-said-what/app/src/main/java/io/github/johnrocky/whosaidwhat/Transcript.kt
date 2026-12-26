package io.github.johnrocky.whosaidwhat

/** One written word with the time it was said, in seconds, and the number of the person who said it. */
class Word(val text: String, val start: Float, val end: Float, var who: Int)

/** Words that one person said without anybody else in between: words[first..last]. A long speech is several of them. */
class Turn(val who: Int, val first: Int, val last: Int)

/** A finished transcript. The sound it was made from is kept next to it as [id].wav. */
class Transcript(
    val id: String,
    val title: String,
    val made: Long,
    val seconds: Float,
    val words: List<Word>,
    val names: Map<Int, String>,
) {
    fun nameOf(who: Int): String = names[who] ?: "Speaker ${who + 1}"

    val turns: List<Turn> by lazy { turnsOf(words) }

    /** One line for each turn, "Name: what they said". */
    fun asText(): String = turns.joinToString("\n") { t -> nameOf(t.who) + ": " + said(words, t) }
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
