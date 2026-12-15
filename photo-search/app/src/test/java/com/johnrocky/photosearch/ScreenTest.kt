package com.johnrocky.photosearch

import android.content.Intent
import android.graphics.drawable.BitmapDrawable
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import androidx.recyclerview.widget.RecyclerView
import java.io.File
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w360dp-h804dp-mdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ScreenTest {
    @Test
    fun labelsUseTheMeasuredValues() {
        assertEquals(
            "Mistral-Multimodal-Embed-1B · 195 photos · Test phone · offline",
            modelLabel(195, "Test phone"),
        )
        assertEquals("Found in 3.3 s · on this phone", timeLabel(3292.0))
        assertEquals("Found in 1.4 s · on this phone", timeLabel(1410.25))
        assertEquals("similarity 0.29", similarityLabel(0.29100868))
        assertEquals("similarity 0.13", similarityLabel(0.12749005))
    }

    @Test
    fun fromCurrentReadsTheBooleanLaunchExtra() {
        assertFalse(startsFromCurrent(Intent()))
        assertFalse(startsFromCurrent(Intent().putExtra("from_current", false)))
        assertTrue(startsFromCurrent(Intent().putExtra("from_current", true)))
    }

    @Test
    fun lockedPhrasesFitBesideFind() {
        val controller = Robolectric.buildActivity(MainActivity::class.java).create()
        try {
            val content = controller.get().findViewById<ViewGroup>(android.R.id.content)
            val root = content.getChildAt(0) as ViewGroup
            val bar = root.getChildAt(0) as ViewGroup
            val query = bar.getChildAt(0) as EditText
            val find = bar.getChildAt(1) as Button
            val width = View.MeasureSpec.makeMeasureSpec(360, View.MeasureSpec.EXACTLY)
            val height = View.MeasureSpec.makeMeasureSpec(804, View.MeasureSpec.EXACTLY)
            val phrases =
                File(System.getProperty("photo.work"), "queries.tsv")
                    .readLines()
                    .map { it.substringAfter('\t') }
                    .distinct()
            for (phrase in phrases) {
                query.setText(phrase)
                content.measure(width, height)
                content.layout(0, 0, 360, 804)
                val layout = query.layout
                assertTrue(phrase, layout.lineCount in 1..2)
                assertEquals(phrase, phrase.length, layout.getLineEnd(layout.lineCount - 1))
                assertTrue(
                    phrase,
                    layout.height <=
                        query.height - query.compoundPaddingTop - query.compoundPaddingBottom,
                )
                assertEquals(query.height, find.height)
                assertTrue(find.left >= query.right)
            }
            println("${phrases.size} complete phrases fit beside Find at 360 dp")
        } finally {
            controller.destroy()
        }
    }

    @Test
    fun recycledTilesBindCachedBitmapsAndKeepTimingUnderTheHero() {
        val context = RuntimeEnvironment.getApplication()
        val photos =
            context.assets.open("photos.tsv").bufferedReader().useLines { lines ->
                lines
                    .drop(1)
                    .map { it.split('\t') }
                    .filter { it.last() == "include" }
                    .map { Photo(it[0], it[7], it[1]) }
                    .toList()
            }
        val cache = photos.associate { it.hash to it.thumbnail(context) }
        assertEquals(195, cache.size)
        val complete = GalleryState(photos, cache, photos.size, "", false, true)
        assertTrue(complete.readyForTake)
        assertFalse(complete.copy(thumbnails = cache - photos.first().hash).readyForTake)
        assertFalse(complete.copy(indexed = photos.size - 1).readyForTake)
        val tiles = Tiles(context)
        val holder = tiles.onCreateViewHolder(RecyclerView(context), 0)
        val animator = TileAnimator()
        holder.itemView.alpha = 0f
        assertFalse(animator.animateAdd(holder))
        assertEquals(1f, holder.itemView.alpha, 0f)
        assertFalse(animator.isRunning)
        val ranked = photos.asReversed()
        val result = Result("test", ranked.map { Hit(it.id, 0.291) }, 1234.0, 1456.0)
        for (current in listOf(null, result, null)) {
            tiles.show(photos, cache, current)
            val order = if (current == null) photos else ranked
            for ((position, photo) in order.withIndex()) {
                tiles.onBindViewHolder(holder, position)
                assertSame(
                    cache.getValue(photo.hash),
                    (holder.photo.drawable as BitmapDrawable).bitmap,
                )
                assertEquals(
                    current != null && position < 3,
                    holder.label.visibility == View.VISIBLE,
                )
                assertEquals(
                    current != null && position == 0,
                    holder.footer.visibility == View.VISIBLE,
                )
                if (current != null && position == 0) {
                    assertEquals("Found in 1.5 s · on this phone", holder.footer.text)
                    assertEquals(
                        holder.column.indexOfChild(holder.tile) + 1,
                        holder.column.indexOfChild(holder.footer),
                    )
                }
            }
        }
        println(
            "195 thumbnail bitmaps occupy ${cache.values.sumOf { it.allocationByteCount.toLong() }} bytes; 585 synchronous tile binds"
        )
    }
}
