package com.voiceisolator

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import android.os.SystemClock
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
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowLog
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.time.Duration

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w412dp-h824dp-xhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class StudioScreenTest {
    private fun frame(view: View, w: Int = 824, h: Int = 1648): Bitmap {
        view.measure(View.MeasureSpec.makeMeasureSpec(w,View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(h,View.MeasureSpec.EXACTLY))
        view.layout(0,0,w,h)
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

    @Test fun rendersMeasuredStatesAndSwitchesLayers() {
        val activity=Robolectric.buildActivity(Activity::class.java).setup().get()
        val scene=StudioScreen(activity)
        activity.setContentView(scene)
        val x=Audio.read(File(requireNotNull(System.getenv("VOICE_INPUTS")),"demo/sample_14.wav").readBytes()).mono
        val seconds=x.size.toDouble()/Host.rate
        val data=fixture(x,File(requireNotNull(System.getenv("VOICE_GOLDEN"))))
        val source=Spectrogram.render(x)
        scene.showSource("sample_14.wav",source,seconds)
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
        scene.result(data.elapsed*1000,"Linux CPU")
        advance(350)
        val transport=Playback(scene,scene.picture::playhead) { fail(it) }
        val wav=File(activity.filesDir,"sample_14_voice.wav")
        transport.silent(wav,seconds)
        advance((seconds*1000*.35).toLong())
        frame(scene)
        transport.stop()
        assertTrue(visible(scene,"After").isSelected)
        assertTrue(visible(scene,"Send").isEnabled)

        val clean=frame(scene.picture)
        scene.onListen = { scene.select(it) }
        visible(scene,"Before").performClick()
        advance(100)
        val mixed=frame(scene.picture)
        advance(105)
        val noisy=frame(scene.picture)
        assertTrue(visible(scene,"Before").isSelected)
        assertFalse(clean.sameAs(mixed))
        assertFalse(mixed.sameAs(noisy))
        visible(scene,"After").performClick()
        advance(205)
        assertTrue(clean.sameAs(frame(scene.picture)))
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
        val label = "Sample: CC BY 4.0 recordings, mixed"
        scene.sampleLabel(label)
        scene.showSource(input.name, Spectrogram.render(x.mono), seconds)
        scene.message("Ready · Linux CPU")
        val ready = frame(scene, 1080, 2340)
        if (hideTiming) assertNoTimeAxis(scene.picture) else save(ready, "ready")
        assertTrue(visible(scene, label).isShown)
        assertTrue(visible(scene, "Platform 5dB").isShown)
        assertTrue(visible(scene, "Before  ·  0:07").isShown)
        val action = visible(scene, "Isolate voice")
        assertTrue(action.height >= 160 * scene.resources.displayMetrics.density)
        val pos = IntArray(2)
        action.getLocationInWindow(pos)
        println("Ready action center ${pos[0] + action.width / 2},${pos[1] + action.height / 2}")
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
        val running = frame(scene, 1080, 2340)
        if (hideTiming) {
            assertNoTimeAxis(scene.picture)
            assertTrue(scene.findViewsWithTextGone(String.format(Locale.US, "%.1f s", ms / 1000)))
        } else save(running, "running")
        assertTrue(visible(scene, label).isShown)
        advance(210)
        scene.result(ms, "Linux CPU", animated = false)
        save(frame(scene, 1080, 2340), if (hideTiming) "voice-isolator-done" else "done")
        val measured = String.format(Locale.US, "%.1f s of audio\ncleaned in %.1f s", seconds, ms/1000)
        if (hideTiming) {
            assertTrue(scene.findViewsWithTextGone(measured, "cleaned in", "offline · on this phone"))
            assertNoTimeAxis(scene.picture)
        }
        val headline = visible(scene, if (hideTiming) "Voice isolated · offline" else measured) as TextView
        assertTrue(headline.textSize >= 34 * scene.resources.displayMetrics.density)
        if (!hideTiming) assertEquals(2, headline.lineCount)
        for (line in 0 until headline.lineCount) assertEquals(0, headline.layout.getEllipsisCount(line))
        val offline = visible(scene, if (hideTiming) "on this phone" else "offline · on this phone") as TextView
        assertTrue(offline.textSize >= 20 * scene.resources.displayMetrics.density)
        assertTrue(visible(scene, "Send").isEnabled)
        scene.hideTiming = !hideTiming
        assertTrue(visible(scene, if (hideTiming) measured else "Voice isolated · offline").isShown)
        scene.clearSource()
        scene.sampleLabel(null)
        scene.showSource("second_file-name.wav", Spectrogram.render(x.mono), seconds)
        frame(scene, 1080, 2340)
        assertTrue(visible(scene, "Second file name").isShown)
        assertFalse(visible(scene, "Isolate voice").isSelected)
        assertTrue(scene.findViewsWithTextGone(label, "Send", "After", "Platform 5dB"))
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

    @Test fun chartAndControlsRemainVisibleAfterRotation() {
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
    }

    @Test fun silentTakeLogsEpochAndWavAndEndsOnTheAudioClock() {
        val activity=Robolectric.buildActivity(Activity::class.java).setup().get()
        val view=View(activity)
        activity.setContentView(view)
        val positions=mutableListOf<Float?>()
        val playback=Playback(view,positions::add) { fail(it) }
        val take=TakeMode.from(Intent().putExtra("autostart",true).putExtra("silent_play",true))
        val wave=File(activity.filesDir,"voice.wav") // deliberately absent: the clock needs no decoder
        val epoch=System.currentTimeMillis()
        playback.toggle(take,wave,2.0)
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
        playback.toggle(TakeMode(true,false),wave,2.0)
        assertEquals(count,ShadowLog.getLogsForTag("VoiceIsolator").size)
        assertNull(positions.last())
    }
}
