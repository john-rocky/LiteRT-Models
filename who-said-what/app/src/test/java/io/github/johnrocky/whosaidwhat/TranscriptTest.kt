package io.github.johnrocky.whosaidwhat

import org.junit.Assert.assertEquals
import org.junit.Test

class TranscriptTest {
    @Test
    fun noWordsGiveNoTurns() {
        assertEquals(emptyList<Turn>(), turnsOf(emptyList()))
    }

    @Test
    fun onePersonGivesOneTurn() {
        val turns = turnsOf(listOf(word("One", 2), word("two", 2)))
        assertEquals(listOf(Triple(2, 0, 1)), turns.map { Triple(it.who, it.first, it.last) })
    }

    @Test
    fun speakerChangesStartNewTurns() {
        val words = listOf(word("One", 0), word("two", 0), word("Three", 1), word("Four", 0))
        assertEquals(listOf(Triple(0, 0, 1), Triple(1, 2, 2), Triple(0, 3, 3)),
            turnsOf(words).map { Triple(it.who, it.first, it.last) })
    }

    @Test
    fun aLongSpeechIsCutAtTheEndsOfItsSentences() {
        val sentence = List(29) { word("word", 0) } + word("end.", 0)
        val words = sentence + sentence + sentence + sentence + word("Yes.", 1)
        assertEquals(listOf(Triple(0, 0, 89), Triple(0, 90, 119), Triple(1, 120, 120)),
            turnsOf(words).map { Triple(it.who, it.first, it.last) })
    }

    @Test
    fun textUsesNamesAndOneLinePerTurn() {
        val words = listOf(word("Hello,", 0), word("there.", 0), word("Hi!", 1), word("Welcome.", 0))
        val transcript = Transcript("id", "Meeting", 1, 1f, words, mapOf(0 to "Mia"))
        assertEquals("Mia: Hello, there.\nSpeaker 2: Hi!\nMia: Welcome.", transcript.asText())
    }

    private fun word(text: String, who: Int) = Word(text, 0f, 0.25f, who)
}
