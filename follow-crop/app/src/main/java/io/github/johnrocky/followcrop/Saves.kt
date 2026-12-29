package io.github.johnrocky.followcrop

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.widget.Toast
import androidx.compose.runtime.*
import androidx.media3.common.util.UnstableApi

@UnstableApi
object Saves {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var app: Context
    private lateinit var recovery: Recovery
    private val screens = Screens()
    private var state by mutableStateOf(SaveState(), referentialEqualityPolicy())
    private var job: Save? = null
    val session get() = state.session
    val preparing get() = session.writing && !state.started
    val stopping get() = state.stopping
    val encoding get() = job?.encoding == true
    var percent by mutableIntStateOf(0)
        private set
    var video: TallVideo? = null
        private set
    var preparationFailed by mutableStateOf(false)
        private set

    // again: the phone ended the app or rebuilt its screen, and the person did not close it.
    fun attach(context: Context, again: Boolean, changed: () -> Unit) {
        val current = session.opened(again)
        if (current != session) checkpoint(current)
        screens.attach(changed) { load(context.applicationContext, again) }
    }

    private fun load(context: Context, again: Boolean) {
        app = context
        recovery = Recovery(app)
        exportWorker.post {
            var failed = false
            val previous = try {
                recovery.read().opened(again)
            } catch (e: Exception) {
                Log.e(TAG, "Reading crop", e)
                failed = true
                Session()
            }
            val restored = recovery.restore(previous, startup = true).accessible(recovery::readable)
            main.post {
                if (restored == null) message(R.string.source_lost)
                else if (failed) message(R.string.restore_failed)
                checkpoint(restored ?: Session())
                screens.refresh()
            }
        }
    }

    fun detach(changed: () -> Unit) = screens.detach(changed)

    private fun message(id: Int) = Toast.makeText(app, app.getString(id), Toast.LENGTH_LONG).show()

    fun checkpoint(next: Session) {
        val replacement = state.replace(next)
        if (replacement === state) return
        state = replacement
        if (next.writing) percent = 0
        record(next)
    }

    private fun record(next: Session) {
        preparationFailed = false
        if (next.previewSource == null || next.clip !== video?.clip) video = null
        val build = next.clip?.takeIf { video == null && next.previewSource != null }
        exportWorker.post {
            val recorded = recovery.write(next)
            val built = try {
                build?.let { TallVideo(Uri.parse(next.source), it) }
            } catch (e: Exception) {
                Log.e(TAG, "Preparing crop", e)
                null
            }
            main.post {
                if (session === next) {
                    if (!recorded) message(R.string.checkpoint_failed)
                    if (built != null) video = built
                    preparationFailed = build != null && built == null
                    val prepared = state.prepared(next, recorded, video != null)
                    if (prepared !== state) {
                        state = prepared
                        if (prepared.started) start(next, checkNotNull(video))
                        else if (recorded) recordFailure(session)
                    }
                    if (next.clip != null) screens.refresh()
                }
            }
        }
    }

    private fun recordFailure(failed: Session) {
        exportWorker.post {
            if (!recovery.write(failed)) main.post { message(R.string.checkpoint_failed) }
        }
    }

    private fun start(request: Session, crop: TallVideo) {
        val id = request.export?.id
        job = Save(app, crop, request, recovery, progress = { value ->
            main.post { if (state.owns(id)) percent = value }
        }, finished = { result, recorded ->
            main.post {
                val terminal = state.finished(result, recorded)
                if (terminal !== state) {
                    state = terminal
                    job = null
                    if (session.clip == null || session.previewSource == null) video = null
                    if (!recorded) message(R.string.checkpoint_failed)
                    screens.refresh()
                }
            }
        }).also { state.launch(it::cancel, it::start) }
    }

    fun stop() {
        state = state.stop()
        if (stopping) job?.cancel()
    }

    fun recheck() {
        val previous = session
        if (!previous.unknown) return
        exportWorker.post {
            val resolved = recovery.restore(previous, startup = false)
            main.post {
                val next = state.rechecked(previous, resolved)
                if (next !== state) {
                    if (resolved.unknown) message(R.string.restore_failed)
                    else {
                        state = next
                        record(resolved)
                    }
                }
            }
        }
    }
}
