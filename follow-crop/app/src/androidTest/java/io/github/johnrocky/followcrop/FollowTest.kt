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
            scenario.await("cat first frame") { if (it.firstFrame) Unit else null }
            scenario.onActivity { it.tapAt(0.583f, 0.40f) }
            val clip = scenario.await("end of following") { it.result }
            assertTrue(clip.frames > 0)
            assertTrue("Found ${clip.found} of ${clip.frames}", clip.found >= clip.frames * 0.9)

            scenario.onActivity { it.save() }
            val uri: Uri = scenario.await("MediaStore publication") { it.saved }
            try {
                MediaMetadataRetriever().use { reader ->
                    reader.setDataSource(context, uri)
                    fun number(key: Int) = checkNotNull(reader.extractMetadata(key)).toLong()
                    assertEquals(1080L, number(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH))
                    assertEquals(1920L, number(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT))
                    val length = number(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    assertTrue("Saved $length ms for ${clip.durationUs} us",
                        abs(length * 1000 - clip.durationUs) <= 200_000)
                    checkNotNull(reader.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)).recycle()
                }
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
            SystemClock.sleep(100)
        }
        throw AssertionError("Timed out waiting for $stage")
    }
}
