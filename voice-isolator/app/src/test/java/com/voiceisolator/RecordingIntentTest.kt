package com.voiceisolator

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Looper
import android.view.View
import android.widget.TextView
import androidx.core.content.FileProvider
import com.voiceisolator.host.Audio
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
import org.robolectric.util.ReflectionHelpers
import java.io.File
import java.util.concurrent.TimeUnit

/** Only native graph setup is replaced. The activity reads the provider and decodes the WAV. */
@Implements(value = Engine::class, isInAndroidSdk = false)
class PreparedEngine {
    @Implementation
    fun prepare(context: Context, status: (String) -> Unit): Engine.Graph =
        Shadow.newInstanceOf(Engine.Graph::class.java).also { ReflectionHelpers.setField(it, "backend", "CPU") }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], shadows = [PreparedEngine::class], instrumentedPackages = ["com.voiceisolator"])
class RecordingIntentTest {
    @Test fun coldSendWarmViewAndPrivateInputWaitForTap() {
        val ctx = RuntimeEnvironment.getApplication()
        val dir = File(ctx.filesDir, "renders").apply { mkdirs() }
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
                Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
                shadowOf(Looper.getMainLooper()).idle()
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
            val copy = File(ctx.filesDir, "imports/shared-audio")
            assertArrayEquals(File(dir, "incoming-a.wav").readBytes(), copy.readBytes())
            controller.newIntent(intent(Intent.ACTION_VIEW, "incoming_b.wav", .25f))
            awaitReady("Incoming b")
            assertEquals("Recording spectrogram", chartDescription())
            assertArrayEquals(File(dir, "incoming_b.wav").readBytes(), copy.readBytes())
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
            assertFalse(dir.listFiles().orEmpty().any { it.extension == "json" })
        } finally {
            controller.pause().stop().destroy()
        }
    }
}
