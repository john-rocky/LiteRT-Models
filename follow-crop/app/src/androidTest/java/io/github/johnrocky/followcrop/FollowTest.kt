package io.github.johnrocky.followcrop

import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.SystemClock
import androidx.media3.common.util.UnstableApi
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@UnstableApi
@RunWith(AndroidJUnit4::class)
class FollowTest {
    @Test fun followCatAndSave() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.await("startup") { if (it.loaded) Unit else null }
            scenario.onActivity {
                assertTrue(!Saves.session.blocked)
                it.open(Uri.parse(CAT))
            }
            scenario.await("cat first frame") { if (it.firstFrame) Unit else null }
            scenario.onActivity { it.tapAt(0.583f, 0.40f) }
            val video = scenario.await("end of following") { it.result }
            assertTrue(video.frames > 0)
            assertTrue("Found ${video.found} of ${video.frames}", video.found >= video.frames * 0.9)

            scenario.onActivity { it.save() }
            val id = scenario.await("Back during encoding") {
                if (!Saves.encoding) null else {
                    val id = checkNotNull(Saves.session.export).id
                    it.onBackPressedDispatcher.onBackPressed()
                    assertTrue(it.confirmCancel)
                    assertTrue(Saves.encoding)
                    id
                }
            }
            scenario.recreate()
            val uri: Uri = scenario.await("MediaStore publication") { it.saved }
            try {
                scenario.onActivity {
                    assertEquals(id, Saves.session.export?.id)
                    assertTrue(!it.confirmCancel)
                }
                MediaMetadataRetriever().use { reader ->
                    reader.setDataSource(context, uri)
                    fun number(key: Int) = checkNotNull(reader.extractMetadata(key)).toLong()
                    assertEquals(1080L, number(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH))
                    assertEquals(1920L, number(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT))
                    if (video.clip.sound == Sound.KEEP) {
                        assertEquals("yes", reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO))
                    }
                    val length = number(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    assertTrue("Saved $length ms for ${video.durationUs} us",
                        abs(length * 1000 - video.durationUs) <= 200_000)
                    checkNotNull(reader.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)).recycle()
                }
                scenario.recreate()
                assertEquals(uri, scenario.await("saved movie ready") { if (it.outputReady) it.saved else null })
                scenario.onActivity { it.onBackPressedDispatcher.onBackPressed() }
                scenario.await("back to source") { if (it.result == null && it.saved == null && it.firstFrame) Unit else null }
            } finally {
                assertEquals(1, context.contentResolver.delete(uri, null, null))
            }
        }
    }

    private fun <T : Any> ActivityScenario<MainActivity>.await(
        stage: String, read: (MainActivity) -> T?
    ): T {
        val deadline = SystemClock.elapsedRealtime() + 180_000
        while (SystemClock.elapsedRealtime() < deadline) {
            var value: T? = null
            onActivity { value = read(it) }
            value?.let { return it }
            SystemClock.sleep(10)
        }
        throw AssertionError("Timed out waiting for $stage")
    }
}
