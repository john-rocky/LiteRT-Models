package com.voiceisolator

import org.junit.Assert.assertEquals
import org.junit.Test

class ExamplesTest {
    @Test fun menuLabelsMatchAssetsInOrder() {
        assertEquals(listOf(
            "Talking over music" to "music-voice-note.wav",
            "street-voice-note" to "street-voice-note.wav",
            "street-reminder" to "street-reminder.wav",
            "wind-thanks" to "wind-thanks.wav",
        ), examples.map { it.label to "${it.name}.wav" })
    }
}
