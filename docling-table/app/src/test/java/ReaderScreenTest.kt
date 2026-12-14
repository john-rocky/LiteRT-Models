package io.github.johnrocky.litert.tablereader

import android.app.Activity
import android.graphics.Typeface
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w360dp-h800dp-port")
class ReaderScreenTest {
  private fun labels(view: View): List<TextView> =
    when (view) {
      is TextView -> listOf(view)
      is ViewGroup -> (0 until view.childCount).flatMap { labels(view.getChildAt(it)) }
      else -> emptyList()
    }

  @Test
  fun tokenBoundariesDriveTheVisibleGridAndFinalActions() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val ui = ReaderScreen(activity)
    val root = activity.findViewById<ViewGroup>(android.R.id.content)
    fun label(text: String) = labels(root).single { it.text.toString() == text }
    assertFalse(ui.copy.isEnabled)
    ui.appendToken("<doclang><table><ched/>Sample<nl/><fcel/>S-")
    assertEquals(Typeface.BOLD, label("Sample").typeface.style)
    assertFalse(labels(root).any { it.text == "S-" })
    ui.appendToken("01<nl/></table></doclang>")
    ui.finishRead()
    assertNotNull(label("S-01"))
    assertTrue(ui.copy.isEnabled)
    val raw = labels(root).single { it.text.startsWith("<doclang>") }
    assertFalse(raw.isShown)
    label("Show DocLang").performClick()
    assertTrue(raw.isShown)
    assertTrue(raw.isTextSelectable)
    ui.clear()
    ui.appendToken("<doclang><paragraph>Field notes</paragraph></doclang>")
    ui.finishRead()
    assertTrue(label("No table found in this picture").isShown)
    assertTrue(label("Field notes").isShown)
    assertFalse(ui.copy.isEnabled)
  }
}
