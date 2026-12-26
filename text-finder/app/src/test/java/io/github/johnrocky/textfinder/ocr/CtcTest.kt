package io.github.johnrocky.textfinder.ocr

import org.junit.Assert.assertEquals
import org.junit.Test

class CtcTest {
    @Test fun blanksAndRepeatsAndConfidence() {
        val probs = floatArrayOf(
            .1f, .8f, .1f, // A
            .02f, .95f, .03f, // repeated A, ignored even though more confident
            .9f, .05f, .05f, // blank
            .2f, .6f, .2f, // A after blank
            .1f, .2f, .7f, // B
            .8f, .1f, .1f, // blank
        )
        val result = ctcDecode(probs, 6, 3, listOf("", "A", "B"))
        assertEquals("AAB", result.text)
        assertEquals(listOf(0, 3, 4), result.chars.map { it.t })
        assertEquals((.8f.toDouble() + .6f + .7f) / 3, result.score, 1e-12)
    }

    @Test fun tiesPreferFirstClassAndBlankOnlyHasZeroScore() {
        val chars = listOf("", "A", "B")
        val blank = ctcDecode(floatArrayOf(.5f, .5f, .2f, .8f, .1f, .1f), 2, 3, chars)
        assertEquals("", blank.text)
        assertEquals(0.0, blank.score, 0.0)
        val tie = ctcDecode(floatArrayOf(.1f, .45f, .45f), 1, 3, chars)
        assertEquals("A", tie.text)
    }
}
