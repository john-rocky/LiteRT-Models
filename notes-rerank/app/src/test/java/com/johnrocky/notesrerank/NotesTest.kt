package com.johnrocky.notesrerank

import android.content.Context
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class NotesTest {
  private val context: Context
    get() = RuntimeEnvironment.getApplication()

  @Test
  fun seededNotesCanBeAddedEditedAndDeleted() {
    DocumentStore(context).use { store ->
      assertEquals((1..40).map { "N%02d".format(it) }, store.all().map { it.doc.id })
      store.save(null, "My desk key is in the red drawer.")
      val added = store.all().last().doc
      store.cache(added, 12, FloatArray(384) { 1f })
      assertEquals(384, store.all().last().vector!!.size)
      store.save(added, "The key is on the hook.")
      assertNull(store.all().last().vector)
      assertEquals("The key is on the hook.", store.all().last().doc.text)
      store.delete(added)
      assertEquals(40, store.all().size)
    }
  }

  @Test
  fun cardsCarryTheMetricAndShowTheNewLeader() {
    val notes = (1..10).map { Document("N$it", "Note $it") }
    val hits = notes.mapIndexed { i, note -> Hit(note, 1.0 - 0.05 * i) }
    val cards = ResultCards(context)
    fun texts(view: View): List<String> =
      when (view) {
        is TextView -> listOf(view.text.toString())
        is ViewGroup -> (0 until view.childCount).flatMap { texts(view.getChildAt(it)) }
        else -> emptyList()
      }
    cards.show(hits)
    assertEquals(5, cards.childCount)
    assertEquals(5, texts(cards).count { it == "similarity" })
    val answers =
      (listOf(notes[1], notes[0]) + notes.drop(2)).mapIndexed { i, note ->
        Answer(note, 1.0 - i * 0.08)
      }
    cards.show(hits, answers)
    assertEquals(5, texts(cards).count { it == "relevance" })
    val winner =
      (0 until cards.childCount).map { texts(cards.getChildAt(it)) }.single { "Best answer" in it }
    assertTrue("Note 2" in winner && "↑ from #2" in winner)
  }
}
