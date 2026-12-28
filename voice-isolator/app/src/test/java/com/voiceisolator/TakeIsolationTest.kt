package com.voiceisolator

import android.content.Intent
import android.view.View
import com.voiceisolator.host.Audio
import org.json.JSONObject
import org.junit.Assert.*
import org.robolectric.shadows.ShadowAudioRecord
import org.robolectric.shadows.ShadowLog
import org.robolectric.util.ReflectionHelpers
import java.util.concurrent.CountDownLatch
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.*
import java.time.Duration
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class, TestGraph::class], instrumentedPackages = ["com.voiceisolator"])
class TakeIsolationTest : ActivityFixture() {
    private fun messages() = ShadowLog.getLogsForTag("VoiceIsolator").map { it.msg }
    private fun records() = messages().filter { it.startsWith("{") }
    private fun lastRecord() = JSONObject(records().last())

    @Test fun secondActivityCannotChangeWhatTheFirstOneIsolates() = withResult {
        val first = lastRecord()
        val b = File(files, "second.wav")
        Audio.write(b, FloatArray(24000) { .5f })
        controller.pause().stop()
        val second = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", b.path)).setup()
        try {
            drain()
        } finally {
            second.pause().stop().destroy()
        }
        controller.restart().start().resume().visible()
        choose("Isolate again")
        drain()
        main.idleFor(Duration.ofMillis(550))
        drain()
        assertEquals(2, records().size)
        val data = lastRecord()
        assertEquals(input.path, data.getString("input_file"))
        assertEquals(1.0, data.getDouble("audio_seconds"), 0.0)
        assertEquals(first.getString("voice_file"), data.getString("voice_file"))
        val y = Audio.read(File(data.getString("voice_file"))).mono
        val r = Audio.read(File(data.getString("removed_file"))).mono
        assertEquals(48000, y.size)
        assertEquals(y.size, r.size)
        assertArrayEquals(FloatArray(48000) { .15f }, FloatArray(y.size) { y[it] + r[it] }, .00001f)
    }

    @Test fun pendingSaveSurvivesAnotherSameNameTakeAndRecreation() = withResult {
        val expected = File(lastRecord().getString("removed_file")).readBytes()
        choose("Save removed WAV")
        controller.pause().stop()
        Audio.write(input, FloatArray(24000) { .55f })
        val second = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        try {
            drain()
            val buttons = ArrayList<View>()
            second.get().window.decorView.findViewsWithText(buttons, "Isolate voice", View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION)
            assertTrue(buttons.first().performClick())
            drain()
            main.idleFor(Duration.ofMillis(550))
            drain()
            assertEquals(96044L, File(lastRecord().getString("removed_file")).length())
        } finally {
            second.pause().stop().destroy()
        }
        controller.restart().start().resume().visible()
        controller.recreate()
        drain()
        val out = ByteArrayOutputStream()
        exportTo(out)
        assertEquals(192044, expected.size)
        assertEquals(expected.size, out.size())
        assertArrayEquals(expected, out.toByteArray())
    }

    @Test fun timedRecordIsCompleteAtFirstJsonLogEvenWithBusyWorker() {
        val ctx = RuntimeEnvironment.getApplication()
        ctx.getSystemService(android.media.AudioManager::class.java)!!.setStreamVolume(android.media.AudioManager.STREAM_MUSIC,0,0)
        Audio.write(input, FloatArray(48000) { .15f })
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)
            .putExtra("autostart",true).putExtra("silent_play",true)).setup()
        val gate = CountDownLatch(1)
        fun checkPublication(line: String) {
            val data = JSONObject(line)
            val epoch = data.getLong("play_start_epoch_ms")
            assertTrue(epoch > 0)
            assertEquals("PLAY_START $epoch ${data.getString("voice_file")}",
                messages().single { it.startsWith("PLAY_START ") })
            val disk = files.walkTopDown().single { it.isFile && it.extension == "json" }
            assertEquals(line, disk.readLines().single())
        }
        try {
            drain()
            drain()
            Engine.worker.execute { gate.await(10, TimeUnit.SECONDS) }
            main.idleFor(Duration.ofMillis(550))
            // A log already emitted during the reveal must already be readable on disk.
            records().forEach(::checkPublication)
            gate.countDown()
            drain()
            checkPublication(records().single())
        } finally {
            gate.countDown()
            drain()
            controller.pause().stop().destroy()
        }
    }

    @Test fun originalPlaysOnWhileItsVoiceIsIsolated() {
        val ctx = RuntimeEnvironment.getApplication()
        ctx.getSystemService(android.media.AudioManager::class.java)!!.setStreamVolume(android.media.AudioManager.STREAM_MUSIC,0,0)
        Audio.write(input, FloatArray(5 * 48000) { .15f })
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)
            .putExtra("silent_play",true)).setup()
        val gate = CountDownLatch(1)
        try {
            drain()
            val playback = ReflectionHelpers.getField<Playback>(activity, "playback")
            tap("Play Original")
            main.idleFor(Duration.ofMillis(500))
            Engine.worker.execute { gate.await(10, TimeUnit.SECONDS) }
            tap("Isolate voice")
            main.idleFor(Duration.ofMillis(500))
            assertEquals(Track.ORIGINAL, playback.playing)
            gate.countDown()
            drain()
            main.idleFor(Duration.ofMillis(550))
            drain()
            assertNotNull(find("Send"))
            // Another track must stop: its file is about to be written anew.
            assertEquals(Track.VOICE, playback.playing)
            choose("Isolate again")
            assertNull(playback.playing)
            drain()
        } finally {
            gate.countDown()
            drain()
            controller.pause().stop().destroy()
        }
    }

    @Test fun microphoneStopsAndKeepsTheLastPartialBufferAtTheCap() = withResult {
        shadowOf(RuntimeEnvironment.getApplication()).grantPermissions(android.Manifest.permission.RECORD_AUDIO)
        val limit = 120 * 48000
        var supplied = 0
        ShadowAudioRecord.setSource(object : ShadowAudioRecord.AudioRecordSource {
            override fun readInFloatArray(data: FloatArray, offset: Int, size: Int, blocking: Boolean): Int {
                check(supplied < limit) { "Read past the cap" }
                repeat(size) { data[offset + it] = if (supplied + it == limit - 1) .75f else .25f }
                supplied += size
                return size
            }
        })
        try {
            choose("Record")
            drain()
            assertTrue(supplied >= limit)
            assertNotNull("Original should be visible at the cap", find("Play Original"))
            assertTrue(find("Isolate voice")!!.isEnabled)
            assertNull(find("Stop recording"))
            assertNull(find("Retry setup"))
            val wav = files.walkTopDown().single { it.name == "original.wav" && it.length() >= 44 + 4L * limit }
            val track = Audio.read(wav)
            assertEquals(48000, track.rate)
            assertEquals(limit, track.mono.size)
            assertEquals(.25f, track.mono.first(), 0f)
            assertEquals(.75f, track.mono.last(), 0f)
        } finally {
            ShadowAudioRecord.clearSource()
        }
    }
}
