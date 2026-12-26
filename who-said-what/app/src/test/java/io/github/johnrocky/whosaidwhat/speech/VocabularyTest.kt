package io.github.johnrocky.whosaidwhat.speech

import io.github.johnrocky.whosaidwhat.Word
import org.junit.Assert.assertEquals
import org.junit.Test

class VocabularyTest {
  private val vocabulary = Vocabulary("""{"model":{"vocab":{"<unk>":0,"▁":1,"▁This":2,"day":3,"▁to":4,".":5,"<en-US>":6,"Gre":7,"at":8}}}""")

  private fun written(vararg tokens: Pair<Int, Int>) = mutableListOf<Word>().also { words -> vocabulary.write(tokens.map { EmittedToken(it.first, it.second) }, words) }

  @Test
  fun joinsThePiecesOfAWord() {
    val words = written(4 to 10, 3 to 12, 5 to 13)
    assertEquals(listOf("today."), words.map { it.text })
    assertEquals(0.8f, words[0].start, 1e-6f)
    assertEquals(1.04f, words[0].end, 1e-6f) // the full stop does not count
  }

  @Test
  fun aMarkAloneBeginsAWordButIsNone() {
    assertEquals(listOf("today.", "This", "Great"), written(4 to 0, 3 to 1, 5 to 2, 1 to 2, 2 to 3, 1 to 5, 7 to 6, 8 to 7, 1 to 9).map { it.text })
  }

  @Test
  fun leavesOutTheMarksOfTheModel() {
    assertEquals(listOf("This"), written(0 to 0, 2 to 1, 6 to 2, 99 to 3).map { it.text })
  }
}
