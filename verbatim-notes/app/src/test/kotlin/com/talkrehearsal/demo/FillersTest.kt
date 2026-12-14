package com.talkrehearsal.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class FillersTest {
    private fun check(text: String, count: Int, vararg expected: String) {
        val marks = Fillers.match(text)
        assertEquals(count, marks.count)
        assertEquals(expected.toList(), marks.ranges.map { text.substring(it) })
    }
    @Test fun tokens() = check("uh, Um. ER erm hmm!", 5, "uh", "Um", "ER", "erm", "hmm")
    @Test fun embedded() = check("umbrella summer drum shimmer uh2 um’s", 0)
    @Test fun repeats() = check("go go", 1, "go", "go")
    @Test fun successive() = check("Go, go GO, uh uh.", 4, "Go", "go", "GO", "uh", "uh")
    @Test fun separated() = check("go now go", 0)
    @Test fun sentenceEnd() = check("Nobody cares for you. You never did! Did you?", 0)
    @Test fun fillerAfterSentenceEnd() = check("So. Uh, so", 1, "Uh")
    @Test fun empty() = check("", 0)
}
