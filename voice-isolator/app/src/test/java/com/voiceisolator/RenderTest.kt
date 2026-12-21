package com.voiceisolator

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.widget.TextView
import com.voiceisolator.host.Audio
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.*
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class, TestGraph::class], instrumentedPackages = ["com.voiceisolator"])
class RenderTest : ActivityFixture() {
    private val dir get() = File(files, "takes").listFiles()!!.single()
    private val store get() = TakeFiles(files, java.util.UUID.fromString(dir.name))
    private val voice get() = store.voice
    private val removed get() = store.removed
    private val record get() = store.record

    @Test fun saveRemovedSurvivesRecreationWithoutLaunchInput() = withResult {
        val speed = (find("on the CPU") as TextView).text.toString()
        choose("Save removed WAV")
        assertTrue(input.delete())
        controller.recreate()
        drain()
        val out = ByteArrayOutputStream()
        exportTo(out)
        assertArrayEquals(removed.readBytes(), out.toByteArray())
        assertNotNull(find(speed))
        for (row in listOf("Original", "Voice", "Removed")) assertTrue(find("Play $row")!!.isEnabled)
        assertTrue(find("Send")!!.isEnabled)
    }

    @Test fun removedStagingFailureKeepsEntirePreviousRun() = withResult {
        val previous = listOf(voice, removed, record).associateWith { it.readBytes() }
        assertTrue(File(dir, "removed.partial").mkdir())
        choose("Isolate again")
        drain()
        assertNotNull(find("Isolate voice"))
        for ((file, bytes) in previous) assertArrayEquals(file.name, bytes, file.readBytes())
    }

    @Test fun failingExportPreservesRowsAndAllowsRetry() = withResult {
        choose("Save removed WAV")
        exportTo(object : OutputStream() {
            override fun write(b: Int) = throw IOException("No space left")
        })
        assertNotNull(find("No space left"))
        for (row in listOf("Original", "Voice", "Removed")) assertTrue(find("Play $row")?.isEnabled == true)
        assertTrue(find("Send")!!.isEnabled)
        choose("Save WAV")
        val out = ByteArrayOutputStream()
        exportTo(out)
        assertArrayEquals(voice.readBytes(), out.toByteArray())
    }

    @Test fun missingVoiceNeverOpensDestinationAfterRecreation() = withResult {
        choose("Save WAV")
        assertTrue(voice.delete())
        controller.recreate()
        val uri = Uri.parse("content://test/destination.wav")
        var opened = false
        shadowOf(activity.contentResolver).registerOutputStreamSupplier(uri) {
            opened = true
            ByteArrayOutputStream()
        }
        shadowOf(activity).callOnActivityResult(request, Activity.RESULT_OK, Intent().setData(uri))
        drain()
        assertFalse(opened)
        assertNotNull(find("source WAV is no longer available"))
    }

    @Test fun recordStagingFailureKeepsBothWavsAndRecord() = withResult {
        val previous = listOf(voice, removed, record).associateWith { it.readBytes() }
        val blocked = File(dir, "record.partial")
        assertTrue(blocked.mkdir())
        assertThrows(IOException::class.java) {
            store.stage(floatArrayOf(.2f), floatArrayOf(.1f))
            store.publish("{}")
        }
        for ((file, bytes) in previous) assertArrayEquals(file.name, bytes, file.readBytes())
        assertFalse(File(dir, "voice.partial").exists())
        assertFalse(File(dir, "removed.partial").exists())
        assertTrue(blocked.delete())
        store.stage(floatArrayOf(.2f), floatArrayOf(.1f))
        store.publish("{}")
        assertEquals(.2f, Audio.read(voice).mono.single(), 0f)
        assertEquals(.1f, Audio.read(removed).mono.single(), 0f)
        assertEquals("{}", record.readLines().single())
    }

    @Test fun rejectsOneFrameOverLimitBeforePreparingOriginal() {
        // A sparse file exercises the actual WAV header guard without allocating two minutes of samples.
        val frames = 120 * 48000
        Audio.checkDuration(frames.toLong(), 48000)
        Audio.write(input, FloatArray(1))
        RandomAccessFile(input, "rw").use {
            val size = 4 * (frames + 1)
            it.seek(4)
            it.writeInt(Integer.reverseBytes(36 + size))
            it.seek(40)
            it.writeInt(Integer.reverseBytes(size))
            it.setLength(44L + size)
        }
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        try {
            drain()
            assertNotNull(find("120 seconds"))
            assertNull(find("Play Original"))
            assertFalse(File(files, "takes").walkTopDown().any { it.name == "original.wav" || it.name == "record.json" })
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test fun recordingHidesThePreviousOriginalAndKeepsStopEnabled() = withResult {
        shadowOf(RuntimeEnvironment.getApplication()).grantPermissions(android.Manifest.permission.RECORD_AUDIO)
        val gate = java.util.concurrent.CountDownLatch(1)
        // Hold microphone setup until we have inspected the recording state.
        Engine.worker.execute { gate.await(10, TimeUnit.SECONDS) }
        try {
            choose("Record")
            assertNull(find("Play Original"))
            tap("Stop recording")
        } finally {
            gate.countDown()
            drain()
        }
    }

    @Test fun recoverWhenInterruptedBetweenWavRenames() = withResult {
        val previous = listOf(record, removed, voice).associateWith { it.readBytes() }
        for (f in previous.keys) assertTrue(f.renameTo(File(dir, f.name + ".previous")))
        Audio.write(voice, floatArrayOf(.95f))
        assertFalse(record.exists())
        assertTrue(File(dir, "removed.partial").mkdir())
        assertThrows(IOException::class.java) {
            store.stage(floatArrayOf(.8f), floatArrayOf(.1f))
        }
        for ((file, bytes) in previous) assertArrayEquals(bytes, file.readBytes())
    }
}
