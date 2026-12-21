package com.voiceisolator

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Looper
import android.view.View
import android.widget.TextView
import com.voiceisolator.host.Audio
import org.junit.Assert.*
import org.robolectric.Robolectric
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ActivityController
import org.robolectric.shadows.ShadowAlertDialog
import java.io.*
import java.time.Duration
import java.util.concurrent.TimeUnit

abstract class ActivityFixture {
    protected val files get() = RuntimeEnvironment.getApplication().filesDir
    protected val input get() = File(files, "recording.wav")
    protected lateinit var controller: ActivityController<MainActivity>
    protected val activity get() = controller.get()
    protected val main get() = shadowOf(Looper.getMainLooper())

    protected fun drain() {
        Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
        main.idleFor(Duration.ofMillis(35))
        TrackRows.waveformWorker.submit {}.get(30, TimeUnit.SECONDS)
        main.idleFor(Duration.ofMillis(35))
        Engine.worker.submit {}.get(30, TimeUnit.SECONDS)
        main.idle()
    }

    protected fun find(label: String): View? {
        val views = ArrayList<View>()
        activity.window.decorView.findViewsWithText(views, label,
            View.FIND_VIEWS_WITH_CONTENT_DESCRIPTION or View.FIND_VIEWS_WITH_TEXT)
        return views.firstOrNull { it.isShown && (it.contentDescription == label || it is TextView && it.text.contains(label)) }
    }

    protected fun tap(label: String) {
        val view = requireNotNull(find(label)) { label }
        assertTrue(view.isEnabled && view.performClick())
    }

    protected var request = 0
    protected fun choose(label: String) {
        tap("Recording options")
        val dialog = shadowOf(ShadowAlertDialog.getLatestAlertDialog())
        val index = dialog.items.indexOf(label)
        assertTrue(label, index >= 0)
        dialog.clickOnItem(index)
        if (label.startsWith("Save")) request = shadowOf(activity).nextStartedActivityForResult.requestCode
    }

    protected fun exportTo(output: OutputStream) {
        val uri = Uri.parse("content://test/save.wav")
        shadowOf(activity.contentResolver).registerOutputStream(uri, output)
        shadowOf(activity).callOnActivityResult(request,
            Activity.RESULT_OK, Intent().setData(uri))
        drain()
    }

    protected fun render() {
        drain()
        tap("Isolate voice")
        drain()
        main.idleFor(Duration.ofMillis(550))
        drain()
    }

    protected fun withResult(test: () -> Unit) {
        Audio.write(input, FloatArray(48000) { .15f })
        controller = Robolectric.buildActivity(MainActivity::class.java, Intent().putExtra("input", input.path)).setup()
        try {
            render()
            assertNotNull(find("Send"))
            test()
        } finally {
            controller.pause().stop().destroy()
        }
    }

}
