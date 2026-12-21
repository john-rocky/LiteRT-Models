package com.voiceisolator

import android.app.Activity
import android.content.ComponentName
import android.content.Intent
import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import android.widget.TextView
import com.voiceisolator.host.Audio
import com.voiceisolator.host.Host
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
import org.robolectric.shadows.ShadowLog
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.time.Duration

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w412dp-h824dp-xhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class StudioScreenTest {
    private var id = UUID.randomUUID()
    private fun wav(scene: StudioScreen, track: Track, samples: FloatArray): UUID {
        if (track == Track.ORIGINAL) id = UUID.randomUUID()
        val file = TakeFiles(scene.context.filesDir, id).file(track)
        file.parentFile!!.mkdirs()
        Audio.write(file, samples)
        return id
    }

    private fun frame(view: View, w: Int = 824, h: Int = 1648): Bitmap {
        fun layout() {
            view.measure(View.MeasureSpec.makeMeasureSpec(w,View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(h,View.MeasureSpec.EXACTLY))
            view.layout(0,0,w,h)
        }
        layout()
        // Layout requests exact-width envelopes from the production worker.
        TrackRows.waveformWorker.submit {}.get(30, TimeUnit.SECONDS)
        shadowOf(Looper.getMainLooper()).idle()
        layout() // The activity may have laid itself out at its default size while idling.
        return Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888).also { view.draw(Canvas(it)) }
    }
    private fun advance(ms: Long) = shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(ms))

    private fun visible(root: View, label: String): View {
        val views=ArrayList<View>()
        root.findViewsWithText(views,label,View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION or View.FIND_VIEWS_WITH_TEXT)
        return views.first { it.isShown && (it.contentDescription==label || (it is TextView && it.text.toString()==label)) }
    }
    private fun save(bitmap: Bitmap, state: String) {
        val dir = System.getenv("VOICE_UI_DIR")?.let(::File) ?: return
        dir.mkdirs()
        File(dir,"$state.png").outputStream().use {
            assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG,100,it))
        }
    }
    private data class Fixture(val clean: FloatArray, val elapsed: Double, val first: Double)
    private fun fixture(x: FloatArray, golden: File): Fixture {
        val timing=File(golden,"preview-timing.json")
        if (timing.isFile) {
            val measured=JSONObject(timing.readText())
            return Fixture(Audio.read(File(golden,"preview-voice.wav").readBytes()).mono,
                measured.getDouble("seconds"),measured.getDouble("first_window"))
        }
        // The base golden corpus also works. Time a local JVM replay through the actual host.
        var window=0
        var first=0.0
        val start=System.nanoTime()
        val clean=Host.enhance(x,{ _ ->
            val b=ByteBuffer.wrap(File(golden,"sample_14/${window++}-decoder_raw.npy").readBytes())
                .order(ByteOrder.LITTLE_ENDIAN)
            b.position(8)
            val header=b.short.toInt() and 65535
            b.position(10+header)
            FloatArray(b.remaining()/4).also { b.asFloatBuffer().get(it) }
        }) { _,_ -> if (first==0.0) first=(System.nanoTime()-start)/1e9 }
        return Fixture(clean,(System.nanoTime()-start)/1e9,first)
    }

    @Test fun rendersMeasuredStatesAndSwitchesTracks() {
        val activity=Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene=StudioScreen(activity)
        activity.setContentView(scene)
        val x=Audio.read(File(requireNotNull(System.getenv("VOICE_INPUTS")),"demo/sample_14.wav").readBytes()).mono
        val seconds=x.size.toDouble()/Host.rate
        val data=fixture(x,File(requireNotNull(System.getenv("VOICE_GOLDEN"))))
        val source=Spectrogram.render(x)
        scene.showSource("sample_14.wav", source, wav(scene, Track.ORIGINAL, x), seconds)
        scene.message("Ready · Linux CPU")
        scene.availability(true)
        frame(scene)
        assertTrue(visible(scene,"Isolate voice").isEnabled)

        scene.working(SystemClock.elapsedRealtimeNanos()-(data.first*1e9).toLong(),"Linux CPU")
        val split=(6L*Host.rate*Spectrogram.columns/x.size).toInt()
        scene.picture.replace(0,Spectrogram.render(data.clean,0,split))
        advance(220)
        frame(scene)
        val scan=frame(scene.picture)
        advance(250)
        val complete=frame(scene.picture)
        assertFalse("A partial window must differ from the completed sweep",scan.sameAs(complete))

        scene.picture.replace(split,Spectrogram.render(data.clean,split,Spectrogram.columns))
        advance(410)
        scene.finishTimer(data.elapsed*1000)
        wav(scene, Track.VOICE, data.clean)
        wav(scene, Track.REMOVED, Audio.removed(x, data.clean).mono)
        scene.result(data.elapsed*1000, "CPU")
        advance(350)
        val transport = Playback(scene, scene::playhead) { fail(it) }
        val mode = TakeMode(autostart = true, silentPlay = true)
        scene.onListen = { track ->
            transport.toggle(mode, track, TakeFiles(activity.filesDir, id).file(track), seconds)
        }
        frame(scene)
        val voice = visible(scene, "Play Voice")
        val removed = visible(scene, "Play Removed")
        val original = visible(scene, "Play Original")
        transport.silent(TakeFiles(activity.filesDir, id).voice, seconds)
        advance((seconds*1000*.35).toLong())
        assertTrue(voice.isSelected)
        assertSame(voice, visible(scene, "Stop Voice"))
        removed.performClick()
        assertTrue(removed.isSelected)
        assertFalse(voice.isSelected)
        assertTrue(ShadowLog.getLogsForTag("VoiceIsolator").last().msg.endsWith("/removed.wav"))
        original.performClick()
        assertFalse(removed.isSelected)
        assertTrue(original.isSelected)
        original.performClick()
        assertFalse(original.isSelected)
        voice.performClick()
        advance((seconds*1000).toLong() + 50)
        assertFalse(voice.isSelected)
        assertTrue(visible(scene,"Send").isEnabled)
    }

    @Test
    @Config(qualifiers = "w360dp-h780dp-xxhdpi")
    fun sceneTakeAtPhoneWidth() = sceneTake(false)

    @Test
    @Config(qualifiers = "w360dp-h780dp-xxhdpi")
    fun sceneTakeWithoutTimingAtPhoneWidth() = sceneTake(true)

    private fun sceneTake(hideTiming: Boolean) {
        val path = System.getenv("VOICE_SCENE_WAV")
        org.junit.Assume.assumeTrue("Set VOICE_SCENE_WAV for the external scene", path != null)
        val input = File(requireNotNull(path))
        val fixture = File(requireNotNull(System.getenv("VOICE_SCENE_FIXTURE")))
        val x = Audio.read(input.readBytes())
        val clean = Audio.read(File(fixture, "scene-voice.wav").readBytes())
        val seconds = x.mono.size.toDouble() / x.rate
        assertEquals(Host.rate, x.rate)
        assertEquals(x.mono.size, clean.mono.size)
        val ms = 1000 * JSONObject(File(fixture, "scene-timing.json").readText()).getDouble("seconds")
        val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene = StudioScreen(activity).apply { this.hideTiming = hideTiming }
        activity.setContentView(scene)
        val label = "Sample: " + input.nameWithoutExtension
        scene.sampleLabel(label)
        scene.setPadding(0, 84, 0, 72)
        val sourceName = examples.find { it.name == input.nameWithoutExtension }?.label ?: input.name
        scene.showSource(sourceName, Spectrogram.render(x.mono), wav(scene, Track.ORIGINAL, x.mono), seconds)
        scene.message("Preparing the GPU…")
        val preparing = frame(scene, 1080, 2400)
        val waiting = visible(scene, "Isolate voice")
        assertFalse(waiting.isEnabled || waiting.isClickable)
        val buttonPos = IntArray(2)
        waiting.getLocationInWindow(buttonPos)
        val buttonX = buttonPos[0] + waiting.width / 2
        val buttonY = buttonPos[1] + waiting.height / 8
        assertEquals(StudioScreen.disabled, preparing.getPixel(buttonX, buttonY))
        if (!hideTiming) save(preparing, "preparing")
        scene.message("Ready · Linux CPU")
        scene.availability(true)
        val ready = frame(scene, 1080, 2400)
        assertEquals(StudioScreen.gold, ready.getPixel(buttonX, buttonY))
        if (hideTiming) assertNoTimeAxis(scene.picture) else save(ready, "ready")
        assertTrue(visible(scene, label).isShown)
        assertTrue(visible(scene, "Original").isShown)
        assertTrue(visible(scene, Spectrogram.timeLabel(seconds)).isShown)
        assertTrue(scene.findViewsWithTextGone("Play Voice", "Play Removed"))
        val action = visible(scene, "Isolate voice")
        assertTrue(action.height >= 160 * scene.resources.displayMetrics.density)
        val pos = IntArray(2)
        action.getLocationInWindow(pos)
        val source = visible(scene, "Play Original")
        val sourcePos = IntArray(2)
        source.getLocationInWindow(sourcePos)
        assertTrue(source.height > 0 && sourcePos[1] + source.height <= pos[1])
        scene.onAction = { scene.working(SystemClock.elapsedRealtimeNanos(), "Linux CPU") }
        action.performClick()
        advance(1200)
        if (hideTiming) {
            assertTrue(visible(scene, "Isolating voice").isShown)
            assertTrue(scene.findViewsWithTextGone("1.2 s"))
        } else {
            val timer = visible(scene, "1.2 s") as TextView
            assertTrue(timer.textSize >= 48 * scene.resources.displayMetrics.density)
        }
        // This short clip is one inference window. The timer freezes before its 400 ms sweep.
        scene.finishTimer(ms)
        scene.picture.replace(0, Spectrogram.render(clean.mono))
        advance(200)
        val running = frame(scene, 1080, 2400)
        if (hideTiming) {
            assertNoTimeAxis(scene.picture)
            assertTrue(scene.findViewsWithTextGone(String.format(Locale.US, "%.1f s", ms / 1000)))
        } else save(running, "running")
        assertTrue(visible(scene, label).isShown)
        advance(210)
        wav(scene, Track.VOICE, clean.mono)
        wav(scene, Track.REMOVED, Audio.removed(x.mono, clean.mono).mono)
        scene.result(ms, "CPU", animated = false)
        val result = frame(scene, 1080, 2400)
        save(result, if (hideTiming) "voice-isolator-done" else "done")
        val measured = String.format(Locale.US, "%.1f s of audio in %.1f s · on the CPU", seconds, ms/1000)
        if (hideTiming) assertTrue(scene.findViewsWithTextGone(measured, "s of audio"))
        val headline = visible(scene, if (hideTiming) "Voice isolated · offline" else measured) as TextView
        for (line in 0 until headline.lineCount) assertEquals(0, headline.layout.getEllipsisCount(line))
        assertEquals(View.GONE, scene.picture.visibility)
        val location = IntArray(2)
        scene.getLocationInWindow(location)
        val sceneTop = location[1]
        headline.getLocationInWindow(location)
        var bottom = location[1] + headline.height
        for (track in Track.entries) {
            val row = visible(scene, "Play ${track.label}")
            row.getLocationInWindow(location)
            assertTrue(row.isClickable && row.height >= 300 && row.width >= 960)
            assertTrue(location[1] >= bottom)
            bottom = location[1] + row.height
            val name = visible(scene, track.label) as TextView
            assertTrue(name.textSize >= 20 * scene.resources.displayMetrics.density)
            // Inspect the entire graph below the play button. A single column can be silent.
            val height = row.height - 160
            val pixels = IntArray(result.width * height)
            result.getPixels(pixels, 0, result.width, 0, bottom - sceneTop - height, result.width, height)
            assertTrue("Missing ${track.label} waveform", pixels.count { it == track.color } > result.width)
        }
        val send = visible(scene, "Send")
        send.getLocationInWindow(location)
        assertTrue(send.isEnabled && location[1] >= bottom)
        assertTrue(location[1] + send.height <= sceneTop + 2400 - scene.paddingBottom)
        scene.hideTiming = !hideTiming
        assertTrue(visible(scene, if (hideTiming) measured else "Voice isolated · offline").isShown)
        scene.clearSource()
        scene.sampleLabel(null)
        scene.showSource("second_file-name.wav", Spectrogram.render(x.mono), wav(scene, Track.ORIGINAL, x.mono), seconds)
        frame(scene, 1080, 2400)
        assertTrue(visible(scene, "Second file name").isShown)
        assertFalse(visible(scene, "Isolate voice").isSelected)
        assertTrue(scene.findViewsWithTextGone(label, "Send", "Play Voice", "Play Removed"))
    }

    private fun assertNoTimeAxis(chart: Spectrogram) {
        // The bottom 20 dp contains the two Canvas time labels in normal mode.
        val bitmap = frame(chart, chart.width, chart.height)
        val height = (20 * chart.resources.displayMetrics.density).toInt()
        val pixels = IntArray(bitmap.width * height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, bitmap.height - height, bitmap.width, height)
        assertTrue("Time labels drawn beneath the spectrogram", pixels.all { it == 0 })
        bitmap.recycle()
    }

    private fun View.findViewsWithTextGone(vararg terms: String) = terms.all {
        val matches = ArrayList<View>()
        findViewsWithText(matches, it, View.FIND_VIEWS_WITH_TEXT or View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION)
        matches.none { view -> view.isShown }
    }

    @Test fun layoutDefersWavReadsAndReductionToWorkerAtLatestWidth() {
        val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
        val rows = TrackRows(activity).apply { onError = { fail(it) } }
        val source = TakeFiles(activity.filesDir, id).original
        source.parentFile!!.mkdirs()
        val gate = java.util.concurrent.CountDownLatch(1)
        TrackRows.waveformWorker.execute { gate.await(10, TimeUnit.SECONDS) }
        try {
            rows.show(id)
            for (width in listOf(400, 800)) {
                rows.measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(400, View.MeasureSpec.EXACTLY))
                rows.layout(0, 0, width, 400)
            }
            // Layout must finish before the WAV even exists. Every column spans both extrema.
            Audio.write(source, FloatArray(48000) { if (it % 2 == 0) .5f else -.5f })
        } finally {
            gate.countDown()
        }
        val bitmap = frame(rows, 800, 400)
        for (x in 40 until 760) assertEquals(Track.ORIGINAL.color, bitmap.getPixel(x, 220))
    }

    @Test fun originalRendersWithTheModelWorkerBlocked() {
        val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene = StudioScreen(activity)
        activity.setContentView(scene)
        val samples = FloatArray(48000) { if (it % 2 == 0) .5f else -.5f }
        val gate = java.util.concurrent.CountDownLatch(1)
        Engine.worker.execute { gate.await(10, TimeUnit.SECONDS) }
        try {
            var ready = false
            scene.showSource("Test", null, wav(scene, Track.ORIGINAL, samples), 1.0) { ready = true }
            val bitmap = frame(scene)
            advance(40)
            assertTrue(ready)
            val row = visible(scene, "Play Original")
            val pos = IntArray(2)
            row.getLocationInWindow(pos)
            val origin = IntArray(2)
            scene.getLocationInWindow(origin)
            val y = pos[1] - origin[1] + row.height - 30
            assertEquals(Track.ORIGINAL.color, bitmap.getPixel(bitmap.width / 2, y))
        } finally {
            gate.countDown()
        }
    }

    @Test fun tapSpanningOriginalCreationFollowsOnlyTheSameSelection() {
        val activity = Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene = StudioScreen(activity)
        activity.setContentView(scene)
        scene.clearSource()
        var requests = 0
        scene.onAction = { requests++ }
        val button = visible(scene, "Isolate voice")
        val now = SystemClock.uptimeMillis()
        fun touch(action: Int) {
            val event = MotionEvent.obtain(now, now, action, 12f, 12f, 0)
            button.dispatchTouchEvent(event)
            event.recycle()
        }
        touch(MotionEvent.ACTION_DOWN)
        scene.showSource("first", null, UUID.randomUUID(), 1.0)
        touch(MotionEvent.ACTION_UP)
        assertEquals(1, requests)
        touch(MotionEvent.ACTION_DOWN)
        scene.clearSource()
        scene.showSource("second", null, UUID.randomUUID(), 1.0)
        touch(MotionEvent.ACTION_UP)
        assertEquals(1, requests)
    }

    @Test fun mainActivityDeclaresPortrait() {
        val app = RuntimeEnvironment.getApplication()
        val info = app.packageManager.getActivityInfo(ComponentName(app, MainActivity::class.java), 0)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_PORTRAIT, info.screenOrientation)
    }

    @Test fun chartAndControlsRemainVisibleAfterViewResize() {
        val activity=Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene=StudioScreen(activity)
        activity.setContentView(scene)
        var opened=false
        scene.onMenu={ opened=true }
        frame(scene,1600,720)
        assertTrue(scene.picture.height > 600)
        assertTrue(visible(scene,"Isolate voice").isShown)
        visible(scene,"Recording options").performClick()
        assertTrue(opened)
        frame(scene,824,1648)
        assertTrue(scene.picture.width > 740)
        assertTrue(scene.picture.height > 720)
        val samples = FloatArray(100) { .5f }
        scene.showSource("short.wav", Spectrogram.render(samples), wav(scene, Track.ORIGINAL, samples), samples.size.toDouble()/Host.rate)
        wav(scene, Track.VOICE, samples)
        wav(scene, Track.REMOVED, FloatArray(100))
        scene.result(1234.0, "GPU", animated = false)
        frame(scene, 1600, 720)
        assertTrue(visible(scene, "0.0 s of audio in 1.2 s · on this phone's GPU").isShown)
        assertTrue(visible(scene, "Play Removed").height > 0)
        frame(scene, 824, 1648)
        assertTrue(visible(scene, "Play Removed").height > 300)
    }

    @Test fun silentTakeLogsEpochAndWavAndEndsOnTheAudioClock() {
        val activity=Robolectric.buildActivity(Activity::class.java).setup().get()
        val view=View(activity)
        activity.setContentView(view)
        val positions=mutableListOf<Float?>()
        val playback=Playback(view,{ _, position -> positions.add(position) }) { fail(it) }
        val take=TakeMode.from(Intent().putExtra("autostart",true).putExtra("silent_play",true))
        val wave=TakeFiles(activity.filesDir, id).voice // deliberately absent: the clock needs no decoder
        val epoch=System.currentTimeMillis()
        playback.toggle(take,Track.REMOVED,wave,2.0)
        val marker=ShadowLog.getLogsForTag("VoiceIsolator").last().msg.split(" ",limit=3)
        assertEquals("PLAY_START",marker[0])
        assertTrue(marker[1].toLong() in epoch..System.currentTimeMillis())
        assertEquals(wave.absolutePath,marker[2])
        advance(1000)
        assertEquals(.5f,positions.last()!!,.03f)
        advance(1050)
        assertNull(positions.last())
        assertTrue(TakeMode.from(Intent().putExtra("autostart",true)).blocksPlayer)
        assertFalse(TakeMode.from(Intent()).blocksPlayer)
        val count=ShadowLog.getLogsForTag("VoiceIsolator").size
        playback.toggle(TakeMode(true,false),Track.REMOVED,wave,2.0)
        assertEquals(count,ShadowLog.getLogsForTag("VoiceIsolator").size)
        assertNull(positions.last())
    }
}
