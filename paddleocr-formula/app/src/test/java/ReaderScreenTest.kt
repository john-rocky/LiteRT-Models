package io.github.johnrocky.litert.formulareader

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Rect
import android.text.Spanned
import android.text.style.URLSpan
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.webkit.WebView
import android.widget.ImageView
import android.widget.TextView
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ReaderScreenTest {
  @Test
  fun streamOnlyOccupiesSpaceDuringARead() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val screen = ReaderScreen(activity) {}
    fun assertStreamCleared() {
      assertEquals("", screen.stream.text.toString())
      assertEquals(View.GONE, screen.stream.visibility)
      assertEquals(View.VISIBLE, screen.state.visibility)
    }

    assertStreamCleared()
    screen.appendToken("x")
    screen.appendToken("+1")
    assertEquals(View.VISIBLE, screen.stream.visibility)
    assertEquals("x+1", screen.stream.text.toString())
    screen.render("x+1") {}
    assertStreamCleared()
    assertEquals("x+1", screen.code.text.toString())

    screen.appendToken("partial")
    screen.showReadFailure()
    assertStreamCleared()
    assertEquals("Read failed", screen.state.text.toString())

    screen.appendToken("old photo")
    screen.clear()
    assertStreamCleared()
  }

  @Test
  @Config(qualifiers = "w360dp-h780dp-xxhdpi")
  @GraphicsMode(GraphicsMode.Mode.NATIVE)
  fun finishedReadFitsPhoneWithAndWithoutTime() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val screen = ReaderScreen(activity) {}
    val content = activity.window.decorView as ViewGroup
    fun descendants(v: View): Sequence<View> = sequence {
      yield(v)
      if (v is ViewGroup) for (i in 0 until v.childCount) yieldAll(descendants(v.getChildAt(i)))
    }
    for (example in Formula.examples) {
      screen.showCredit(example.credit)
      val credit =
        descendants(content).filterIsInstance<TextView>().single {
          it.text.toString() == example.credit.text
        }
      val spans = credit.text as Spanned
      val links =
        spans.getSpans(0, spans.length, URLSpan::class.java).associate {
          spans.subSequence(spans.getSpanStart(it), spans.getSpanEnd(it)).toString() to it.url
        }
      assertEquals(example.credit.links, links)
      val raw =
        javaClass.getResource("/reference-${example.id.removePrefix("maxwell-")}.txt")!!.readText()
      screen.render(raw) {}
      for (show in listOf(true, false)) {
        if (show) activity.intent.removeExtra("show_time")
        else activity.intent.putExtra("show_time", false)
        screen.showReadTime(1234)
        assertEquals(if (show) View.VISIBLE else View.GONE, screen.timing.visibility)
        // Reserve 72 dp of the 1080 x 2340 display for system bars.
        val width = 1080
        val height = 2124
        fun exact(n: Int) = View.MeasureSpec.makeMeasureSpec(n, View.MeasureSpec.EXACTLY)
        content.measure(exact(width), exact(height))
        content.layout(0, 0, width, height)
        fun visible(v: View) =
          Rect().also {
            assertTrue(
              "${v.javaClass.simpleName} ${v.width}x${v.height} visibility=${v.visibility}, parent=${(v.parent as View).height}",
              v.getLocalVisibleRect(it),
            )
          }
        assertEquals(Formula.examples.map { it.label }, screen.examples.map { it.contentDescription })
        val (first, second) = screen.examples
        assertEquals(first.top, second.top)
        assertTrue(first.right <= second.left)
        for (card in screen.examples) {
          val thumb = descendants(card).filterIsInstance<ImageView>().single()
          assertNotNull(thumb.drawable)
          assertEquals(Rect(0, 0, card.width, card.height), visible(card))
          assertEquals(Rect(0, 0, thumb.width, thumb.height), visible(thumb))
        }
        assertEquals(credit.height, visible(credit).height())
        for (line in 0 until credit.lineCount) assertEquals(0, credit.layout.getEllipsisCount(line))
        assertTrue("${example.id} credit has ${credit.lineCount} lines", credit.lineCount in 1..2)
        assertEquals(screen.copy.height, visible(screen.copy).height())
        val web = descendants(content).filterIsInstance<WebView>().single()
        // Robolectric stubs WebView measurement. Check the on-screen frame allocated to it.
        val drawing = web.parent as View
        assertTrue(drawing.height > 0)
        assertEquals(drawing.height, visible(drawing).height())
        assertEquals(View.VISIBLE, web.visibility)
        assertEquals(ViewGroup.LayoutParams.MATCH_PARENT, web.layoutParams.height)
        assertEquals(ViewGroup.LayoutParams.MATCH_PARENT, web.layoutParams.width)
        val box = visible(screen.code)
        assertTrue(screen.code.isTextSelectable)
        assertEquals(raw, screen.code.text.toString())
        assertEquals(0, box.top)
        assertTrue(screen.code.lineCount >= 2)
        assertTrue(box.bottom >= screen.code.totalPaddingTop + screen.code.layout.getLineBottom(1))
      }
      screen.showCredit(null)
      assertEquals(View.GONE, credit.visibility)
    }
  }

  @Test
  fun rawFallbackShowsOriginalAndReason() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val screen = ReaderScreen(activity) {}
    val original = "No formula on this page."
    screen.showRaw(original)
    fun labels(v: View): List<String> =
      when {
        v.visibility != View.VISIBLE -> emptyList()
        v is TextView -> listOf(v.text.toString())
        v is ViewGroup -> (0 until v.childCount).flatMap { labels(v.getChildAt(it)) }
        else -> emptyList()
      }
    val visible = labels(activity.window.decorView)
    assertTrue(original in visible)
    assertTrue("Could not draw this LaTeX" in visible)
    screen.clear()
    assertFalse(original in labels(activity.window.decorView))
  }

  @Test
  fun dragMovesAndResizesInSourceCoordinates() {
    val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
    val crop = CropView(activity)
    activity.setContentView(crop)
    val image = Raster(100, 100, IntArray(10000))
    crop.show(
      Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888),
      image,
      Box(20, 20, 80, 80),
      false,
    )
    crop.layout(0, 0, 1040, 1040) // scale = 10 view pixels per source pixel, offset = 20
    fun drag(x: Float, y: Float, dx: Float, dy: Float, start: Long) {
      for ((index, action) in
        listOf(MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE, MotionEvent.ACTION_UP)
          .withIndex()) {
        val event =
          MotionEvent.obtain(
            start,
            start + index * 100,
            action,
            if (index == 0) x else x + dx,
            if (index == 0) y else y + dy,
            0,
          )
        crop.onTouchEvent(event)
        event.recycle()
      }
    }
    drag(520f, 520f, 100f, -50f, 1000)
    assertEquals(Box(30, 15, 90, 75), crop.box)
    drag(920f, 770f, -100f, 100f, 3000)
    assertEquals(Box(30, 15, 80, 85), crop.box)
  }
}
