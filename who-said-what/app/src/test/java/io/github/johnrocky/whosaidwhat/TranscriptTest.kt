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

    @Test
    fun addsLinesForPeopleWithNoStoredVoice() {
        val words = listOf(Word("Hi", 0f, 1f, 1), Word("Hello", 2f, 3f, 0), Word("Bye", 4f, 5f, 1))
        val pieces = listOf(VoicePiece(3f, 4f, 2), VoicePiece(1.5f, 3.5f, 0))
        val t = Transcript("id", "Meeting", 1, 5f, words, emptyMap(), pieces)
        assertEquals(listOf(VoicePiece(0f, 1f, 1), pieces[1], pieces[0], VoicePiece(4f, 5f, 1)), t.voicePieces)
    }

    @Test
    fun movingTheOnlyLineMovesTheWholeStretch() {
        val words = listOf(Word("Hi", 2f, 3f, 0))
        val result = moveVoice(listOf(VoicePiece(1f, 4f, 0)), words, Turn(0, 0, 0), 1, 5f)
        assertEquals(listOf(VoicePiece(1f, 4f, 1)), result)
    }

    @Test
    fun cutsAStretchBetweenTwoLinesOfTheSamePerson() {
        val words = listOf(Word("Hi", 0f, 1f, 0), Word("Hello", 1.5f, 2f, 1), Word("Bye", 3f, 4f, 0))
        val pieces = listOf(VoicePiece(0f, 4.5f, 0))
        assertEquals(listOf(VoicePiece(0f, 2f, 0), VoicePiece(2f, 4.5f, 2)),
            moveVoice(pieces, words, Turn(0, 2, 2), 2, 5f))
        assertEquals(listOf(VoicePiece(0f, 2f, 2), VoicePiece(2f, 4.5f, 0)),
            moveVoice(pieces, words, Turn(0, 0, 0), 2, 5f))
    }

    @Test
    fun makesAStretchFromWordsOnlyIfTheDestinationDoesNotTouchTheLine() {
        val words = listOf(Word("Hi", 1f, 1.5f, 0), Word("there", 1.5f, 2f, 0))
        val line = Turn(0, 0, 1)
        assertEquals(listOf(VoicePiece(1f, 2f, 1)), moveVoice(emptyList(), words, line, 1, 3f))
        val pieces = listOf(VoicePiece(1.5f, 2.5f, 1))
        assertEquals(pieces, moveVoice(pieces, words, line, 1, 3f))
    }

    @Test
    fun movingALineKeepsItsPauseAndDropsShortStretches() {
        val words = listOf(Word("Hi", 1f, 1.5f, 0), Word("again", 3f, 3.5f, 0))
        val pieces = listOf(VoicePiece(0f, 0.04f, 0), VoicePiece(0.5f, 2f, 0), VoicePiece(2.5f, 4f, 0))
        assertEquals(listOf(VoicePiece(0.5f, 2f, 1), VoicePiece(2.5f, 4f, 1)),
            moveVoice(pieces, words, Turn(0, 0, 1), 1, 5f))
    }

    private fun word(text: String, who: Int) = Word(text, 0f, 0.25f, who)
}
