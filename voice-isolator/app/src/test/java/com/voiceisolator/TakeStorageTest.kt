package com.voiceisolator

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import com.voiceisolator.host.Audio
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowAlertDialog
import java.time.Duration
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.UUID

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class, TestGraph::class], instrumentedPackages = ["com.voiceisolator"])
class TakeStorageTest : ActivityFixture() {
    private val takes get() = File(files, "takes")

    @Test fun startupKeepsTwentyLatestFoldersOnly() {
        drain()
        val folders = List(23) { i ->
            File(takes, UUID.randomUUID().toString()).apply {
                mkdirs()
                File(this, "original.wav").writeText("test")
                assertTrue(setLastModified(100000L + i * 1000))
            }
        }
        val unrelated = File(files, "model").apply { mkdir() }
        val other = File(takes, "not-a-folder").apply { writeText("keep") }
        TakeFiles.prune(files)
        assertEquals(folders.takeLast(20).toSet(), takes.listFiles()!!.filter { it.isDirectory }.toSet())
        assertTrue(unrelated.isDirectory && other.isFile)
    }

    @Test fun readySurvivesRecreationAndReplacementOfLaunchFile() {
        val x = FloatArray(24000) { .3f }
        Audio.write(input, x)
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        try {
            drain()
            val dir = takes.listFiles()!!.single()
            Audio.write(input, FloatArray(12000) { .5f })
            controller.recreate()
            render()
            assertEquals(dir, takes.listFiles()!!.single())
            assertArrayEquals(x, Audio.read(File(dir, "original.wav")).mono, 0f)
            val record = JSONObject(File(dir, "record.json").readText())
            assertEquals(input.path, record.getString("input_file"))
            assertEquals(x.size, Audio.read(File(record.getString("voice_file"))).mono.size)
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test fun sameActivitySavesFirstTakeAndSendsCurrentVoice() = withResult {
        val first = takes.listFiles()!!.single()
        val expected = File(first, "voice.wav").readBytes()
        choose("Save WAV")
        Audio.write(input, FloatArray(24000) { .5f })
        controller.newIntent(Intent().putExtra("input", input.path))
        render()
        val second = takes.listFiles()!!.single { it != first }
        val state = Bundle()
        controller.saveInstanceState(state)
        assertEquals(first.name, state.getString("exportId"))
        assertEquals(second.name, state.getString("takeId"))
        for (key in listOf("exportSource", "original", "voice", "removed", "inputPath", "sourceName", "displayName")) {
            assertFalse(state.containsKey(key))
        }
        controller.recreate()
        drain()
        val out = ByteArrayOutputStream()
        exportTo(out)
        assertArrayEquals(expected, out.toByteArray())
        // Each Robolectric method has a new filesDir. Attach the manifest provider to this one.
        val info = activity.packageManager.resolveContentProvider("com.voiceisolator.voice", 0)
        Robolectric.buildContentProvider(FileProvider::class.java).create(requireNotNull(info))
        tap("Send")
        val chooser = shadowOf(activity).nextStartedActivity
        val send = requireNotNull(IntentCompat.getParcelableExtra(chooser, Intent.EXTRA_INTENT, Intent::class.java))
        val uri = requireNotNull(IntentCompat.getParcelableExtra(send, Intent.EXTRA_STREAM, Uri::class.java))
        assertTrue(uri.path!!.endsWith("/${second.name}/voice.wav"))
        assertArrayEquals(File(second, "voice.wav").readBytes(), activity.contentResolver.openInputStream(uri)!!.use { it.readBytes() })
    }

    @Test fun timingOnlyLaunchDuringRerunKeepsTheSameTake() = withResult {
        val first = takes.listFiles()!!.single()
        choose("Isolate again")
        controller.newIntent(Intent().putExtra("hide_timing", true))
        drain()
        main.idleFor(Duration.ofMillis(550))
        drain()
        assertEquals(first, takes.listFiles()!!.single())
        assertNotNull(find("Voice isolated · offline"))
        assertTrue(find("Send")!!.isEnabled)
    }

    @Test fun anOldSaveMenuCannotTargetANewerTake() = withResult {
        tap("Recording options")
        val menu = shadowOf(ShadowAlertDialog.getLatestAlertDialog())
        val index = menu.items.indexOf("Save WAV")
        assertTrue(index >= 0)
        Audio.write(input, FloatArray(24000) { .5f })
        controller.newIntent(Intent().putExtra("input", input.path))
        render()
        menu.clickOnItem(index)
        assertNull(shadowOf(activity).nextStartedActivityForResult)
    }
}
