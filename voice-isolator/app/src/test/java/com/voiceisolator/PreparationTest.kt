package com.voiceisolator

import android.content.Intent
import android.media.AudioManager
import android.os.SystemClock
import android.view.MotionEvent
import android.view.ViewGroup
import android.widget.TextView
import com.voiceisolator.host.Audio
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.After
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadow.api.Shadow
import org.robolectric.shadows.ShadowAlertDialog
import org.robolectric.shadows.ShadowLog
import java.io.File
import java.time.Duration
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class, TestGraph::class], instrumentedPackages = ["com.voiceisolator"])
class PreparationTest : ActivityFixture() {
    private val engine get() = Shadow.extract<PreparedEngine>(Engine)
    @Before fun simulateGpu() { engine.compile = { "GPU" } }
    @After fun resetEngine() { engine.compile = { "CPU" } }

    private val gpu = CountDownLatch(1)
    private val releaseGpu = CountDownLatch(1)
    private val cpu = CountDownLatch(1)
    private val releaseCpu = CountDownLatch(1)
    private fun records() = ShadowLog.getLogsForTag("VoiceIsolator").filter { it.msg.startsWith("{") }
    private fun awaitStage(stage: CountDownLatch) {
        assertTrue("Preparation stage was never reached", stage.await(10, TimeUnit.SECONDS))
        main.idle()
    }

    private fun preparing(auto: Boolean = false, fallback: Boolean = false, failFirst: Boolean = false, test: () -> Unit) {
        val ctx = RuntimeEnvironment.getApplication()
        ctx.getSystemService(AudioManager::class.java)!!.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        Audio.write(input, FloatArray(24000) { .25f })
        engine.compile = { status ->
            status("Preparing the GPU…")
            gpu.countDown()
            check(releaseGpu.await(30, TimeUnit.SECONDS))
            check(!failFirst) { "Test setup failure" }
            if (fallback) {
                status("GPU unavailable · preparing CPU (8 threads)…")
                cpu.countDown()
                check(releaseCpu.await(30, TimeUnit.SECONDS))
                "CPU"
            } else "GPU"
        }
        val intent = Intent().putExtra("input", input.path).putExtra("autostart", auto)
        controller = Robolectric.buildActivity(MainActivity::class.java, intent).setup()
        try {
            // Drain the input and preview only. Engine.worker will then be blocked in prepare.
            Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
            main.idleFor(Duration.ofMillis(35))
            TrackRows.waveformWorker.submit {}.get(30, TimeUnit.SECONDS)
            main.idleFor(Duration.ofMillis(35))
            awaitStage(gpu)
            assertWaiting("Preparing the GPU")
            test()
        } finally {
            releaseGpu.countDown()
            releaseCpu.countDown()
            controller.pause().stop().destroy()
            drain()
        }
    }

    private fun assertWaiting(status: String) {
        assertNotNull(find(status))
        assertFalse(requireNotNull(find("Isolate voice")).isEnabled)
        assertNull(find("Isolating voice"))
        assertTrue(records().isEmpty())
        assertFalse(files.walkTopDown().any { it.name == "voice.wav" })
    }

    private fun finish(backend: String, expected: File = input) {
        drain()
        drain()
        main.idleFor(Duration.ofMillis(550))
        drain()
        assertTrue("Expected a published result with Send enabled", find("Send")?.isEnabled == true)
        val record = JSONObject(records().single().msg)
        assertEquals(backend, record.getString("backend"))
        assertEquals(expected.path, record.getString("input_file"))
    }

    @Test fun buttonAndItsLabelStayDisabledUntilGpuReturns() = preparing {
        val button = find("Isolate voice") as ViewGroup
        val label = (0 until button.childCount).map(button::getChildAt).filterIsInstance<TextView>().single()
        assertFalse("The visible Isolate voice label is enabled during setup", label.isEnabled)
        assertFalse("The button still advertises a click action", button.isClickable)
        releaseGpu.countDown()
        drain()
        assertNotNull(find("Ready · GPU"))
        assertTrue(button.isEnabled && button.isClickable && label.isEnabled)
        assertTrue(records().isEmpty())
        tap("Isolate voice")
        finish("GPU")
    }

    @Test fun autostartWaitsThroughGpuFailureAndCpuPreparation() = preparing(auto = true, fallback = true) {
        releaseGpu.countDown()
        awaitStage(cpu)
        assertWaiting("preparing CPU")
        releaseCpu.countDown()
        finish("CPU")
    }

    @Test fun recreationWhilePreparingRetainsOneAutostartForTheSameTake() = preparing(auto = true) {
        val original = files.walkTopDown().single { it.name == "original.wav" }
        controller.recreate()
        releaseGpu.countDown()
        finish("GPU")
        assertEquals(original, files.walkTopDown().single { it.name == "original.wav" })
    }

    @Test fun tapsWhileOpeningAreKeptForTheIncomingTake() {
        Audio.write(input, FloatArray(24000) { .25f })
        val open = CountDownLatch(1)
        Engine.worker.execute { open.await(30, TimeUnit.SECONDS) }
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        try {
            assertWaiting("Opening recording")
            tapWhileDisabled()
            assertNotNull(find("Isolation queued"))
            open.countDown()
            finish("GPU")
        } finally {
            open.countDown()
            controller.pause().stop().destroy()
            drain()
        }
    }

    @Test fun queuedTapFollowsSelectedExampleAcrossRecreationBeforeOriginalExists() {
        Audio.write(input, FloatArray(24000) { .25f })
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        val open = CountDownLatch(1)
        try {
            drain()
            Engine.worker.execute { open.await(30, TimeUnit.SECONDS) }
            choose("Examples")
            val menu = shadowOf(ShadowAlertDialog.getLatestAlertDialog())
            menu.clickOnItem(menu.items.indexOf("street-voice-note"))
            assertWaiting("Opening example")
            tapWhileDisabled()
            controller.recreate()
            assertNotNull("Recreation reopened the launch input", find("Opening example"))
            open.countDown()
            finish("GPU", File("street-voice-note.wav"))
        } finally {
            open.countDown()
            controller.pause().stop().destroy()
            drain()
        }
    }

    private fun tapWhileDisabled() {
        val button = requireNotNull(find("Isolate voice"))
        repeat(2) {
            val now = SystemClock.uptimeMillis()
            for (action in listOf(MotionEvent.ACTION_DOWN, MotionEvent.ACTION_UP)) {
                val event = MotionEvent.obtain(now, now, action, 20f, 20f, 0)
                button.dispatchTouchEvent(event)
                event.recycle()
            }
        }
    }

    @Test fun earlyTapsWaitForFallbackAndCoalesce() = preparing(fallback = true) {
        tapWhileDisabled()
        releaseGpu.countDown()
        awaitStage(cpu)
        assertWaiting("preparing CPU")
        assertNotNull("No acknowledgement of the queued tap", find("Isolation queued"))
        releaseCpu.countDown()
        finish("CPU")
    }

    @Test fun deliveredClickDuringPreparationRunsOnceWhenReady() = preparing {
        // A click can already be in the UI queue when the view is disabled.
        repeat(2) { requireNotNull(find("Isolate voice")).performClick() }
        assertWaiting("Preparing the GPU")
        releaseGpu.countDown()
        finish("GPU")
    }

    @Test fun timingOnlyIntentDoesNotConsumeWaitingAutostart() = preparing(auto = true) {
        controller.newIntent(Intent().putExtra("hide_timing", true))
        releaseGpu.countDown()
        finish("GPU")
        assertNotNull(find("Voice isolated · offline"))
    }

    @Test fun failedPreparationKeepsRequestUntilSuccessfulRetry() = preparing(auto = true, failFirst = true) {
        releaseGpu.countDown()
        drain()
        assertTrue(records().isEmpty())
        assertNotNull(find("Test setup failure"))
        assertNull(find("Isolate voice"))
        engine.compile = { "CPU" }
        tap("Retry setup")
        finish("CPU")
    }

    @Test fun clearedLaunchOptionsStayClearedOnRecreation() {
        val ctx = RuntimeEnvironment.getApplication()
        ctx.getSystemService(AudioManager::class.java)!!.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        Audio.write(input, FloatArray(24000) { .25f })
        val request = Intent().putExtra("input", input.path).putExtra("label", "Test caption")
            .putExtra("silent_play", true)
        controller = Robolectric.buildActivity(MainActivity::class.java, request).setup()
        try {
            drain()
            assertNotNull(find("Test caption"))
            controller.newIntent(Intent().putExtra("hide_timing", false))
            assertNull(find("Test caption"))
            controller.recreate()
            drain()
            assertNull(find("Test caption"))
            tap("Isolate voice")
            finish("GPU")
            assertFalse(JSONObject(records().single().msg).getBoolean("silent_play"))
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test fun replacementAutostartSurvivesRecreationDuringPreparation() = preparing {
        val other = File(files, "new-request.wav")
        Audio.write(other, FloatArray(12000) { .5f })
        controller.newIntent(Intent().putExtra("input", other.path).putExtra("autostart", true))
        controller.recreate()
        releaseGpu.countDown()
        finish("GPU", other)
    }

    @Test fun waitingActivityDoesNotStartAnotherActivitysTake() = preparing(auto = true) {
        val other = File(files, "other.wav")
        Audio.write(other, FloatArray(12000) { .5f })
        controller.pause().stop()
        val second = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", other.path)).setup()
        try {
            releaseGpu.countDown()
            repeat(3) { drain() }
            main.idleFor(Duration.ofMillis(550))
            drain()
            val record = JSONObject(records().single().msg)
            assertEquals(input.path, record.getString("input_file"))
            assertEquals(24000, Audio.read(File(record.getString("voice_file"))).mono.size)
            val buttons = ArrayList<android.view.View>()
            second.get().window.decorView.findViewsWithText(buttons, "Isolate voice",
                android.view.View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION)
            assertTrue(buttons.single().isEnabled)
        } finally {
            second.pause().stop().destroy()
            controller.restart().start().resume().visible()
        }
    }

    @Test fun replacementInputDoesNotInheritAutostart() = preparing(auto = true) {
        val other = File(files, "replacement.wav")
        Audio.write(other, FloatArray(12000) { .5f })
        controller.newIntent(Intent().putExtra("input", other.path))
        releaseGpu.countDown()
        repeat(3) { drain() }
        assertNotNull(find("Replacement"))
        assertTrue(requireNotNull(find("Isolate voice")).isEnabled)
        assertTrue(records().isEmpty())
    }

    @Test fun restoredResultRequiresLiveGraphBeforeOfferingRerun() = withResult {
        engine.compile = { status ->
            status("Preparing the GPU…")
            gpu.countDown()
            check(releaseGpu.await(30, TimeUnit.SECONDS))
            "GPU"
        }
        try {
            // Fence the restore read before the UI can enqueue a blocking compile.
            val startRead = CountDownLatch(1)
            Engine.worker.execute { startRead.await(10, TimeUnit.SECONDS) }
            val opened = try {
                controller.recreate()
                Engine.worker.submit {}
            } finally {
                startRead.countDown()
            }
            opened.get(30, TimeUnit.SECONDS)
            main.idle()
            assertTrue(find("Send")?.isEnabled == true)
            tap("Recording options")
            val menu = ShadowAlertDialog.getLatestAlertDialog()
            assertFalse("Rerun offered with only a saved backend name",
                "Isolate again" in shadowOf(menu).items)
            menu.dismiss()
            awaitStage(gpu)
            assertNotNull(find("Preparing the GPU"))
            releaseGpu.countDown()
            drain()
            assertEquals(1, records().size)
            choose("Isolate again")
            drain()
            main.idleFor(Duration.ofMillis(550))
            drain()
            assertEquals(2, records().size)
        } finally {
            releaseGpu.countDown()
            drain()
        }
    }
}
