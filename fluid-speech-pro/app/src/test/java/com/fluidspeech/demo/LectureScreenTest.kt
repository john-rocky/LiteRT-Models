package com.fluidspeech.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.media.AudioManager
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File
import java.text.SimpleDateFormat
import java.time.Duration
import java.util.Date
import java.util.Locale
import java.util.zip.GZIPInputStream
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.annotation.LooperMode
import org.robolectric.shadows.ShadowLog

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w360dp-h780dp-xxhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@LooperMode(LooperMode.Mode.PAUSED)
class LectureScreenTest {
    private val record: JSONObject by lazy {
        val input = requireNotNull(javaClass.getResourceAsStream("/hour-preview.json.gz"))
        JSONObject(GZIPInputStream(input).bufferedReader().use { it.readText() })
    }
    private val words by lazy {
        val all = record.getJSONArray("words")
        (0 until all.length()).map { i ->
            all.getJSONArray(i).let { Word(it.getInt(0), it.getInt(1), it.getLong(2)) }
        }
    }

    private fun advance(ms: Long) = shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(ms))

    private class Frame(val activity: Activity, val root: FrameLayout, val screen: LectureScreen) {
        fun layout() {
            val w = activity.dp(360)
            val h = activity.dp(780)
            root.measure(
                View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(h, View.MeasureSpec.EXACTLY),
            )
            root.layout(0, 0, w, h)
        }

        fun png(name: String) {
            layout()
            val bitmap = Bitmap.createBitmap(root.width, root.height, Bitmap.Config.ARGB_8888)
            root.draw(Canvas(bitmap))
            val out = File(requireNotNull(System.getProperty("fluid.render.dir")))
            out.mkdirs()
            File(out, "$name.png").outputStream().use {
                assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it))
            }
            assertEquals(1080, bitmap.width)
            assertEquals(2340, bitmap.height)
            bitmap.recycle()
        }
    }

    private fun frame(seek: (Word) -> Unit = {}): Frame {
        val ctrl = Robolectric.buildActivity(Activity::class.java)
        ctrl.get().setTheme(R.style.FluidTheme)
        val a = ctrl.setup().get()
        val root = FrameLayout(a).apply { setBackgroundColor(Ink.ground) }
        val screen = LectureScreen(a, {}, {}, seek)
        root.addView(screen)
        screen.paddingForBars(0, a.dp(30), 0, a.dp(20))
        // JVM has no SystemUI process. Only this test supplies device chrome.
        Settings.Global.putInt(a.contentResolver, Settings.Global.AIRPLANE_MODE_ON, 1)
        val time =
            TextView(a).apply {
                text = SimpleDateFormat("HH:mm", Locale.US).format(Date(System.currentTimeMillis()))
                gravity = Gravity.CENTER_VERTICAL
                textSize = 13f
                setTextColor(Ink.paper)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            }
        root.addView(
            time,
            FrameLayout.LayoutParams(-2, a.dp(28), Gravity.TOP or Gravity.START).apply {
                leftMargin = a.dp(22)
            },
        )
        root.addView(
            PreviewPlane(a),
            FrameLayout.LayoutParams(a.dp(20), a.dp(20), Gravity.TOP or Gravity.END).apply {
                rightMargin = a.dp(22)
                topMargin = a.dp(4)
            },
        )
        root.addView(
            View(a).apply { background = a.surface(Ink.dim, 4) },
            FrameLayout.LayoutParams(a.dp(96), a.dp(4), Gravity.CENTER_HORIZONTAL or Gravity.BOTTOM)
                .apply { bottomMargin = a.dp(6) },
        )
        a.setContentView(root)
        return Frame(a, root, screen).also { it.layout() }
    }

    @Test
    fun readyShowsRecordingAndWaitsForTap() {
        val f = frame()
        assertFalse(f.screen.search.isShown)
        f.screen.status("Ready for on-device transcription")
        var starts = 0
        f.screen.ready("holmes-twice.wav", record.getDouble("audio_seconds")) { starts++ }
        f.layout()
        assertTrue(f.screen.findViewsWithTextValue("Holmes twice"))
        assertTrue(f.screen.findViewsWithTextValue("1:02:08"))
        val button =
            f.screen.findDescendants().filterIsInstance<TextView>().single {
                it.text == "Transcribe"
            }
        assertTrue(button.height >= f.activity.dp(160))
        assertEquals(button.height, button.width)
        val open =
            f.screen.findDescendants().filterIsInstance<TextView>().single {
                it.text == "Open recording"
            }
        for (control in listOf(button, open)) {
            val bounds = android.graphics.Rect()
            assertTrue(control.getLocalVisibleRect(bounds))
            assertEquals(control.height, bounds.height())
        }
        assertEquals(0, starts)
        logCenter("transcribe", f.root, button)
        f.png("ready")
        button.performClick()
        assertEquals(1, starts)
    }

    @Test
    fun streamingCountersAndLatestPassage() {
        val f = frame()
        val s = f.screen
        val part = record.getJSONObject("partial")
        s.begin("holmes-twice.wav", record.getDouble("audio_seconds"))
        // Reconstruct the preceding window from its measured boundary before the captured update.
        val previousEnd = record.getLong("previous_end_sample")
        val previousWords = words.takeWhile { it.sample < previousEnd }
        val previousText = record.getString("text").substring(0, previousWords.last().end)
        s.progress(previousText, previousWords, previousEnd / 16000.0, 0.0)
        f.layout()
        advance(700)
        s.progress(
            record.getString("text").substring(0, part.getInt("chars")),
            words.take(part.getInt("words")),
            part.getDouble("audio_seconds"),
            part.getDouble("elapsed_ms"),
        )
        f.layout()
        advance(210)
        f.layout()
        assertFalse(s.search.isShown)
        assertTrue(s.findViewsWithTextValue(duration(part.getDouble("audio_seconds"))))
        assertTrue(
            part.getDouble("audio_seconds") / record.getDouble("audio_seconds") in 0.29..0.31
        )
        assertCounters(s, part.getDouble("audio_seconds"), part.getDouble("elapsed_ms"))
        f.png("running")
    }

    @Test
    fun resultTypesQueryThenSelectsFirstTimedHit() {
        var selected: Word? = null
        val f = frame { selected = it }
        val s = f.screen
        s.begin("holmes-twice.wav", record.getDouble("audio_seconds"))
        s.finish(
            record.getString("text"),
            words,
            record.getDouble("audio_seconds"),
            record.getDouble("elapsed_ms"),
            record.getDouble("x_real_time"),
            "on the Linux CPU",
            false,
        )
        assertTrue(s.search.hasFocus())
        f.layout()
        logCenter("empty-search", f.root, s.search)
        s.queueQuery("Holmes")
        advance(80)
        assertEquals("H", s.search.text.toString())
        advance(80)
        assertEquals("Ho", s.search.text.toString())
        assertNull(selected)
        advance(325)
        assertEquals("Holmes", s.search.text.toString())
        f.layout()
        advance(80)
        f.layout()
        val expected = findHits(record.getString("text"), words, "Holmes")
        assertTrue(expected.size > 1)
        assertEquals(expected, s.hits)
        assertEquals(expected.first(), selected)
        advance(400)
        assertCounters(s, record.getDouble("audio_seconds"), record.getDouble("elapsed_ms"))
        f.png("done")
        val later = expected.last()
        val results =
            s.findDescendants()
                .filterIsInstance<androidx.recyclerview.widget.RecyclerView>()
                .single { it.adapter?.itemCount == expected.size }
        results.scrollToPosition(expected.lastIndex)
        f.layout()
        requireNotNull(results.findViewHolderForAdapterPosition(expected.lastIndex))
            .itemView
            .performClick()
        f.layout()
        f.root.viewTreeObserver.dispatchOnPreDraw()
        advance(400)
        assertEquals(later, selected)
        assertTrue(
            s.findViewsWithTextValue(
                "${position(later.seconds)}   ·   ${record.getString("text").substring(later.start, later.end)}"
            )
        )
        val reader = s.findDescendants().filterIsInstance<TranscriptReader>().single()
        val visibleText = reader.findDescendants().filterIsInstance<TextView>().map { it.text }
        assertTrue(
            visibleText.filterIsInstance<android.text.Spanned>().any { para ->
                para
                    .getSpans(0, para.length, android.text.style.BackgroundColorSpan::class.java)
                    .any { it.backgroundColor == Ink.shadow }
            }
        )
        // Exercise both input routes used by an IME and by adb shell input text.
        s.search.selectAll()
        val connection =
            requireNotNull(s.search.onCreateInputConnection(android.view.inputmethod.EditorInfo()))
        assertTrue(connection.commitText("Watson", 1))
        assertEquals(findHits(record.getString("text"), words, "Watson"), s.hits)
        s.search.selectAll()
        val keyboard =
            android.view.KeyCharacterMap.load(android.view.KeyCharacterMap.VIRTUAL_KEYBOARD)
        keyboard.getEvents("holmes".toCharArray()).forEach { f.activity.dispatchKeyEvent(it) }
        assertEquals("holmes", s.search.text.toString())
        assertEquals(expected, s.hits)
        f.layout()
        val firstChip =
            requireNotNull(
                results.findViewHolderForAdapterPosition(
                    (results.layoutManager as androidx.recyclerview.widget.LinearLayoutManager)
                        .findFirstVisibleItemPosition()
                )
            )
        firstChip.itemView.performClick()
        assertEquals(expected[firstChip.bindingAdapterPosition], selected)
        s.search.setText("no-such-word")
        assertTrue(s.hits.isEmpty())
        s.queueQuery("Holmes")
        s.begin("Another recording", null)
        advance(1000)
        assertEquals("", s.search.text.toString())
        assertFalse(s.search.isShown)
    }

    @Test
    fun silentClockStartsAtZeroAndSeeksBySample() {
        val samples = mutableListOf<Long>()
        val clock = SilentClock(samples::add)
        val path = "/data/user/0/com.fluidspeech.demo/files/fixtures/holmes-09.wav"
        clock.start(path, 32000)
        advance(80)
        assertTrue(samples.last() in 1000..1600)
        clock.seek(16000)
        advance(80)
        assertTrue(samples.last() in 17000..17600)
        advance(2000)
        assertEquals(32000L, samples.last())
        val messages = ShadowLog.getLogsForTag("FluidSpeech").map { it.msg }
        assertTrue(messages.any { it.matches(Regex("PLAY_START [0-9]+ " + Regex.escape(path))) })
        assertTrue(
            messages.any { it.matches(Regex("PLAY_SEEK [0-9]+ 16000 " + Regex.escape(path))) }
        )
        clock.stop()
    }

    @Test
    fun queryIntentRestoresBaseTakeAndLogsFirstSeek() {
        val app = RuntimeEnvironment.getApplication()
        val audio = app.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        audio.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        val directory = File(app.filesDir, "fixtures").apply { mkdirs() }
        val wav = File(directory, "chapter.wav").apply { createNewFile() }
        File(app.filesDir, "take.json")
            .writeText(
                JSONObject()
                    .put("input", wav.name)
                    .put("backend", "cpu")
                    .put("audio_seconds", record.getDouble("audio_seconds"))
                    .put("elapsed_ms", record.getDouble("elapsed_ms"))
                    .put("x_real_time", record.getDouble("x_real_time"))
                    .put("transcript", record.getString("text"))
                    .put("word_offsets_utf16_and_sample", record.getJSONArray("words"))
                    .toString()
            )
        val intent =
            Intent(app, MainActivity::class.java)
                .putExtra("query", "Holmes")
                .putExtra("silent_play", true)
        val controller = Robolectric.buildActivity(MainActivity::class.java, intent).setup()
        advance(1200)
        val logs = ShadowLog.getLogsForTag("FluidSpeech").map { it.msg }
        val first = findHits(record.getString("text"), words, "Holmes").first()
        assertTrue(logs.any { it.startsWith("PLAY_START ") && it.endsWith(wav.canonicalPath) })
        assertTrue(logs.contains("hit offset=${first.start} sample=${first.sample}"))
        assertTrue(
            logs.any {
                it.startsWith("PLAY_SEEK ") && it.endsWith(" ${first.sample} ${wav.canonicalPath}")
            }
        )
        // The same singleTop activity must discard its visible result on the next ready intent.
        val ready =
            Intent(app, MainActivity::class.java)
                .putExtra("input", "fixtures/chapter.wav")
                .putExtra("backend", "npu")
        val length = android.media.MediaMetadataRetriever.METADATA_KEY_DURATION
        val data =
            org.robolectric.shadows.util.DataSource.toDataSource(
                controller.get(),
                android.net.Uri.fromFile(wav),
            )
        org.robolectric.shadows.ShadowMediaMetadataRetriever.addMetadata(data, length, "3612000")
        controller.newIntent(ready)
        val screen =
            controller
                .get()
                .findViewById<android.view.ViewGroup>(android.R.id.content)
                .getChildAt(0) as LectureScreen
        awaitReady(screen, "Chapter")
        assertTrue(screen.findViewsWithTextValue("1:00:12"))
        assertFalse(screen.complete)
        assertFalse(screen.search.isShown)
        val go =
            screen.findDescendants().filterIsInstance<TextView>().single { it.text == "Transcribe" }
        // The JVM phone has no NPU. A tap exercises the real start validation without inference.
        go.performClick()
        assertTrue(screen.findViewsWithTextValue("Backend unavailable on this device"))
        controller.pause().stop().destroy()
    }

    private fun awaitReady(screen: LectureScreen, title: String) {
        val end = System.nanoTime() + Duration.ofSeconds(5).toNanos()
        while (System.nanoTime() < end) {
            shadowOf(Looper.getMainLooper()).idle()
            if (
                screen.findDescendants().filterIsInstance<TextView>().any {
                    it.isShown && it.text == title
                }
            )
                return
            Thread.sleep(10)
        }
        fail("Ready screen did not show $title")
    }

    @Test
    fun sharedStreamAndPickerBothWaitForATap() {
        val app = RuntimeEnvironment.getApplication()
        val uri = android.net.Uri.parse("content://recordings/42")
        val bytes = byteArrayOf(7, 2, 9)
        val resolver = shadowOf(app.contentResolver)
        resolver.registerInputStreamSupplier(uri) { bytes.inputStream() }
        fun displayName(name: String) {
            resolver.setCursor(
                uri,
                object : org.robolectric.fakes.BaseCursor() {
                    override fun moveToFirst() = true

                    override fun getString(index: Int) = name

                    override fun close() {}
                },
            )
        }
        displayName("shared-session.wav")
        val send =
            Intent(Intent.ACTION_SEND)
                .setClass(app, MainActivity::class.java)
                .setType("audio/wav")
                .putExtra(Intent.EXTRA_STREAM, uri)
        val controller = Robolectric.buildActivity(MainActivity::class.java, send).setup()
        val activity = controller.get()
        val screen =
            activity.findViewById<android.view.ViewGroup>(android.R.id.content).getChildAt(0)
                as LectureScreen
        awaitReady(screen, "Shared session")
        assertArrayEquals(
            bytes,
            requireNotNull(File(app.filesDir, "recordings").listFiles()).single().readBytes(),
        )
        val picker =
            screen.findDescendants().filterIsInstance<TextView>().single {
                it.text == "Open recording"
            }
        picker.performClick()
        val request = shadowOf(activity).nextStartedActivityForResult
        assertEquals(Intent.ACTION_OPEN_DOCUMENT, request.intent.action)
        assertEquals("audio/*", request.intent.type)
        displayName("new-recording.wav")
        shadowOf(activity).receiveResult(request.intent, Activity.RESULT_OK, Intent().setData(uri))
        awaitReady(screen, "New recording")
        assertFalse(screen.complete)
        assertFalse(screen.search.isShown)
        controller.pause().stop().destroy()
    }

    private fun assertCounters(screen: LectureScreen, audio: Double, elapsedMs: Double) {
        val labels = screen.findDescendants().filterIsInstance<TextView>().filter { it.isShown }
        val time = labels.single { it.text == duration(audio) }
        val elapsed =
            labels.single { it.text == String.format(Locale.US, "%.1f s", elapsedMs / 1000) }
        assertEquals(59f * screen.resources.displayMetrics.scaledDensity, time.textSize, .1f)
        assertEquals(time.textSize, elapsed.textSize, .1f)
        for (label in listOf(time, elapsed)) {
            assertEquals(1, label.lineCount)
            assertTrue(label.layout.getLineWidth(0) <= label.width)
        }
    }

    private fun logCenter(label: String, root: FrameLayout, view: View) {
        val rect = android.graphics.Rect(0, 0, view.width, view.height)
        root.offsetDescendantRectToMyCoords(view, rect)
        println("$label center ${rect.centerX()},${rect.centerY()} bounds $rect")
    }

    private fun View.findDescendants(): List<View> =
        if (this is android.view.ViewGroup)
            (0 until childCount).flatMap { getChildAt(it).findDescendants() } + this
        else listOf(this)

    private fun View.findViewsWithTextValue(value: String): Boolean {
        val found = arrayListOf<View>()
        findViewsWithText(found, value, View.FIND_VIEWS_WITH_TEXT)
        return found.any { it is TextView && it.text == value }
    }

    private class PreviewPlane(context: Context) : View(context) {
        private val pen = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Ink.paper }

        override fun onDraw(canvas: Canvas) {
            if (
                Settings.Global.getInt(
                    context.contentResolver,
                    Settings.Global.AIRPLANE_MODE_ON,
                    0,
                ) != 1
            )
                return
            canvas.save()
            canvas.scale(width / 24f, height / 24f)
            val plane =
                Path().apply {
                    moveTo(11f, 2f)
                    lineTo(13f, 2f)
                    lineTo(14f, 10f)
                    lineTo(22f, 15f)
                    lineTo(22f, 17f)
                    lineTo(14f, 15f)
                    lineTo(13f, 20f)
                    lineTo(16f, 22f)
                    lineTo(12f, 21f)
                    lineTo(8f, 22f)
                    lineTo(11f, 20f)
                    lineTo(10f, 15f)
                    lineTo(2f, 17f)
                    lineTo(2f, 15f)
                    lineTo(10f, 10f)
                    close()
                }
            canvas.drawPath(plane, pen)
            canvas.restore()
        }
    }
}
