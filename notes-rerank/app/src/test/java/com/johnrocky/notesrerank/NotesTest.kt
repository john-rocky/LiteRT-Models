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
    fun labels(view: View): List<TextView> =
      when (view) {
        is TextView -> listOf(view)
        is ViewGroup -> (0 until view.childCount).flatMap { labels(view.getChildAt(it)) }
        else -> emptyList()
      }

    fun row(index: Int) = labels(cards.getChildAt(index)).associateBy { it.text.toString() }

    cards.show(hits)
    assertEquals(3, cards.childCount)
    assertEquals(3, labels(cards).count { it.text == "similarity" })
    assertTrue("Note 1" in row(0))
    assertEquals(1f, row(0).getValue("Search's pick").alpha, 0f)
    assertEquals(1, labels(cards).count { it.text == "Search's pick" })

    val reordered = listOf(notes[1], notes[0]) + notes.drop(2)
    cards.show(hits, reordered.map { Answer(it, 0.5) })
    assertEquals(3, cards.childCount)
    assertEquals(3, labels(cards).count { it.text == "relevance" })
    assertTrue(row(0).keys.containsAll(listOf("Note 2", "Best answer", "↑ from #2")))
    assertTrue(row(1).keys.containsAll(listOf("Note 1", "↓ from #1")))
    assertEquals(0.6f, row(1).getValue("Search's pick").alpha, 0f)

    cards.show(hits)
    val scores = listOf(0.9, 0.01, 0.00999)
    cards.show(hits, reordered.mapIndexed { i, note -> Answer(note, scores.getOrElse(i) { 0.0 }) })
    assertEquals(2, cards.childCount)
    assertTrue("Note 1" in row(1) && "0.010" in row(1))

    cards.show(hits)
    cards.show(hits, notes.map { Answer(it, 0.001) })
    assertEquals(0, cards.childCount)
  }
}
