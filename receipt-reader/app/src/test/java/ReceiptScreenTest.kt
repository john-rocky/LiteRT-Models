package io.github.johnrocky.litert.ovisreceipt

import android.app.Activity
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w393dp-h825dp-mdpi", manifest = Config.NONE)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ReceiptScreenTest {
  @Test
  fun portraitLayoutKeepsPhotoAndActionsVisibleInBothModes() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val screen = ReceiptScreen(activity)
    val content = activity.findViewById<ViewGroup>(android.R.id.content)
    val width = View.MeasureSpec.makeMeasureSpec(393, View.MeasureSpec.EXACTLY)
    val height = View.MeasureSpec.makeMeasureSpec(825, View.MeasureSpec.EXACTLY)
    for (fullText in listOf(false, true)) {
      screen.setMode(fullText, Receipt.defaultKeys)
      repeat(2) {
        content.measure(width, height)
        content.layout(0, 0, 393, 825)
      }
      assertTrue("Photo height ${screen.photo.height}", screen.photo.height in 420..620)
      assertTrue("Read button bottom ${screen.read.bottom}", screen.read.bottom in 700..825)
      assertEquals(if (fullText) View.VISIBLE else View.GONE, screen.document.visibility)
    }
    screen.setMode(false, Receipt.defaultKeys)
    val raw = "This is not JSON."
    screen.appendRaw(raw)
    fun labels(view: View): List<String> =
      when (view) {
        is TextView -> listOf(view.text.toString())
        is ViewGroup -> (0 until view.childCount).flatMap { labels(view.getChildAt(it)) }
        else -> emptyList()
      }
    assertTrue(labels(content).containsAll(listOf("Store", "Date", "Total", "Currency", raw)))
    screen.showField("store_name", "GREENLEAF MARKET")
    screen.showField("date", "-")
    assertTrue(labels(content).containsAll(listOf("GREENLEAF MARKET", "-")))
  }
}
