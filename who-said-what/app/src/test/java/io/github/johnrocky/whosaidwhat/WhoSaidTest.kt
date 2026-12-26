package io.github.johnrocky.whosaidwhat

import io.github.johnrocky.whosaidwhat.people.Activity
import org.junit.Assert.assertEquals
import org.junit.Test

class WhoSaidTest {
    /** Four seconds: person 0 speaks from [a] to [b], person 1 from [c] to [d]. */
    private fun activity(a: Float, b: Float, c: Float, d: Float): Activity {
        val sure = ByteArray(400 * Activity.MAX_PEOPLE)
        for (f in 0 until 400) {
            if (f / 100f in a..b) sure[f * Activity.MAX_PEOPLE] = 240.toByte()
            if (f / 100f in c..d) sure[f * Activity.MAX_PEOPLE + 1] = 240.toByte()
        }
        return Activity(400, sure)
    }

    private fun people(text: String, step: Float, activity: Activity) =
        whoSaid(text.split(" ").mapIndexed { i, w -> Word(w, 0.24f + i * step, 0.24f + i * step + 0.16f, -1) }, activity).toList()

    @Test
    fun noWordsNoPeople() = assertEquals(0, whoSaid(emptyList(), activity(0f, 1f, 2f, 3f)).size)

    @Test
    fun everyWordGetsThePersonWhoIsHeard() {
        assertEquals(listOf(0, 0, 0, 0, 1, 1, 1), people("I can do that. Thank you all.", 0.5f, activity(0f, 1.95f, 2f, 4f)))
    }

    @Test
    fun theChangeFallsOnTheEndOfTheSentence() {
        // The voices change a little early, in the middle of "page".
        assertEquals(listOf(0, 0, 0, 1, 1, 1), people("the help page. Great. Leo, where", 0.5f, activity(0f, 1.15f, 1.16f, 4f)))
    }

    @Test
    fun oneShortSoundOfSomebodyElseDoesNotBreakASentence() {
        assertEquals(listOf(0, 0, 0, 0, 0), people("we ran out of sandwiches", 0.5f, activity(0f, 4f, 1f, 1.1f)))
    }
}
