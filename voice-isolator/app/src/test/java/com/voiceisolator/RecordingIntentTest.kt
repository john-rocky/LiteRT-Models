package com.voiceisolator

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioManager
import android.os.Looper
import android.view.View
import android.widget.TextView
import androidx.core.content.FileProvider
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
import org.robolectric.annotation.Implementation
import org.robolectric.annotation.Implements
import org.robolectric.shadow.api.Shadow
import org.robolectric.shadows.ShadowLog
import org.robolectric.util.ReflectionHelpers
import java.io.File
import java.time.Duration
import java.util.concurrent.TimeUnit

/** Only native graph setup is replaced. The activity reads the provider and decodes the WAV. */
@Implements(value = Engine::class, isInAndroidSdk = false)
class PreparedEngine {
    var compile: ((String) -> Unit) -> String = { "CPU" }

    @Implementation
    fun prepare(context: Context, status: (String) -> Unit): Engine.Graph {
        val backend = compile(status)
        return Shadow.newInstanceOf(Engine.Graph::class.java).also {
            ReflectionHelpers.setField(it, "backend", backend)
        }
    }
}

/** A nonzero correction exercises the real host, WAV writer and activity without a native Android graph. */
@Implements(value = Engine.Graph::class, isInAndroidSdk = false)
class TestGraph {
    @Implementation
    fun run(data: Host.Inputs) = FloatArray(Host.bins * Host.frames * 4) {
        if (it % 4 == 0) -.25f else 0f
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class], instrumentedPackages = ["com.voiceisolator"])
class RecordingIntentTest {
    private fun awaitSetup() {
        val main = shadowOf(Looper.getMainLooper())
        Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
        main.idleFor(Duration.ofMillis(35))
        TrackRows.waveformWorker.submit {}.get(30, TimeUnit.SECONDS)
        main.idleFor(Duration.ofMillis(35))
        Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
        main.idle()
    }

    @Test fun coldSendWarmViewAndPrivateInputWaitForTap() {
        val ctx = RuntimeEnvironment.getApplication()
        val info = ctx.packageManager.resolveContentProvider("com.voiceisolator.voice", 0)
        Robolectric.buildContentProvider(FileProvider::class.java).create(requireNotNull(info))
        val dir = File(ctx.filesDir, "takes").apply { mkdirs() }
        fun intent(action: String, name: String, value: Float): Intent {
            val wav = File(dir, name)
            Audio.write(wav, FloatArray(1024) { value })
            val uri = FileProvider.getUriForFile(ctx, "com.voiceisolator.voice", wav)
            val request = Intent(action)
            if (action == Intent.ACTION_SEND) request.setType("audio/wav").putExtra(Intent.EXTRA_STREAM, uri)
            else request.setDataAndType(uri, "audio/wav")
            val targets = ctx.packageManager.queryIntentActivities(request, PackageManager.MATCH_DEFAULT_ONLY)
            assertTrue(targets.any { it.activityInfo.name == MainActivity::class.java.name })
            return request
        }
        val send = intent(Intent.ACTION_SEND, "incoming-a.wav", .5f)
            .putExtra("hide_timing", true).putExtra("label", "A sample").putExtra("autostart", true)
        val controller = Robolectric.buildActivity(MainActivity::class.java, send).setup()
        try {
            val activity = controller.get()
            fun awaitReady(name: String): View {
                awaitSetup()
                val root = activity.window.decorView
                val views = ArrayList<View>()
                root.findViewsWithText(views, name, View.FIND_VIEWS_WITH_TEXT)
                assertTrue(name, views.any { it is TextView && it.isShown && it.text == name })
                views.clear()
                root.findViewsWithText(views, "Isolate voice", View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION)
                return views.single { it.isShown && it.isEnabled }
            }
            fun chartDescription(): String {
                val scene = activity.findViewById<android.view.ViewGroup>(android.R.id.content).getChildAt(0) as StudioScreen
                return scene.picture.contentDescription.toString()
            }
            awaitReady("Incoming a")
            assertEquals("Recording spectrogram", chartDescription())
            fun originals() = dir.walkTopDown().filter { it.name == "original.wav" }.toSet()
            val first = originals().single()
            assertArrayEquals(Audio.read(File(dir, "incoming-a.wav")).mono, Audio.read(first).mono, 0f)
            controller.newIntent(intent(Intent.ACTION_VIEW, "incoming_b.wav", .25f))
            awaitReady("Incoming b")
            assertEquals("Recording spectrogram", chartDescription())
            val second = (originals() - first).single()
            assertArrayEquals(Audio.read(File(dir, "incoming_b.wav")).mono, Audio.read(second).mono, 0f)
            assertArrayEquals(Audio.read(File(dir, "incoming-a.wav")).mono, Audio.read(first).mono, 0f)
            val privateWav = File(ctx.filesDir, "manual-take.wav")
            File(dir, "incoming_b.wav").copyTo(privateWav)
            controller.newIntent(Intent().putExtra("input", privateWav.path).putExtra("hide_timing", false))
            awaitReady("Manual take")
            assertTrue(chartDescription().endsWith(" seconds"))
            controller.newIntent(intent(Intent.ACTION_SEND, "incoming-c.wav", .25f))
            awaitReady("Incoming c")
            assertTrue(chartDescription().endsWith(" seconds"))
            controller.newIntent(Intent().putExtra("hide_timing", true))
            awaitReady("Incoming c")
            assertEquals("Recording spectrogram", chartDescription())
            val oldLabel = ArrayList<View>()
            activity.window.decorView.findViewsWithText(oldLabel, "A sample", View.FIND_VIEWS_WITH_TEXT)
            assertFalse(oldLabel.any { it.isShown })
            assertEquals(4, originals().size)
            assertFalse(dir.walkTopDown().any { it.extension == "json" })
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    @Config(shadows = [TestGraph::class])
    fun silentAutostartWritesBothTracksAndLogsOneRecord() {
        val ctx = RuntimeEnvironment.getApplication()
        val audio = requireNotNull(ctx.getSystemService(AudioManager::class.java))
        audio.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        val input = File(ctx.filesDir, "take.wav")
        val samples = FloatArray(48000) { if (it % 100 < 50) .25f else -.25f }
        Audio.write(input, samples)
        val request = Intent().putExtra("input", input.path).putExtra("autostart", true)
            .putExtra("silent_play", true)
        val controller = Robolectric.buildActivity(MainActivity::class.java, request).setup()
        try {
            val main = shadowOf(Looper.getMainLooper())
            // The input and isolation jobs each post their completion to the main thread.
            awaitSetup()
            Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
            main.idle()
            main.idleFor(Duration.ofMillis(450))
            Engine.worker.submit {}.get(30, TimeUnit.SECONDS) // Persist the silent clock start.
            val dir = File(ctx.filesDir, "takes").listFiles()!!.single()
            assertEquals(setOf("original.wav", "voice.wav", "removed.wav", "record.json"),
                dir.list()!!.toSet())
            assertArrayEquals(samples, Audio.read(File(dir, "original.wav")).mono, 0f)
            val line = File(dir, "record.json").readLines().single()
            val record = JSONObject(line)
            assertEquals(input.path, record.getString("input_file"))
            assertTrue(record.getBoolean("silent_play"))
            assertTrue(record.has("play_start_epoch_ms"))
            assertTrue(ShadowLog.getLogsForTag("VoiceIsolator").any { it.msg == line })
            fun read(track: String): FloatArray {
                val wav = File(dir, "$track.wav")
                assertEquals(wav.absolutePath, record.getString("${track}_file"))
                val audioTrack = Audio.read(wav.readBytes())
                assertEquals(48000, audioTrack.rate)
                assertEquals(samples.size, audioTrack.mono.size)
                return audioTrack.mono
            }
            val voice = read("voice")
            val removed = read("removed")
            assertTrue(removed.any { it != 0f })
            assertArrayEquals(FloatArray(samples.size) { samples[it] - voice[it] }, removed, 0f)
        } finally {
            controller.pause().stop().destroy()
        }
    }
}
