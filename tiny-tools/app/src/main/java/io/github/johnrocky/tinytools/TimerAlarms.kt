package io.github.johnrocky.tinytools

import android.app.AlarmManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Handler
import android.os.SystemClock

class TimerReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val id = intent.data?.lastPathSegment ?: return
        val at = intent.getLongExtra("at", -1)
        val start = intent.getLongExtra("start", -1)
        if (at < 0 || start < 0) return
        val shop = (context.applicationContext as TinyTools).workshop
        val result = goAsync()
        shop.timerBroadcast(id, at, start, result::finish)
    }
}

internal class TimerAlarms(
    private val app: Context,
    private val main: Handler,
    private val cue: (String, Long, Long) -> Long,
) {
    private val manager = app.getSystemService(AlarmManager::class.java)
    private val callbacks = mutableMapOf<String, Pair<Long, Runnable>>()

    fun dueAt(id: String) = callbacks[id]?.first

    fun set(id: String, at: Long, start: Long, restoring: Boolean) {
        callbacks.remove(id)?.second?.let(main::removeCallbacks)
        val previous = pending(id)
        // On a cold start an older alarm may be waiting to deliver its cue.
        if (!restoring || previous == null) {
            cancel(previous)
            val pending = PendingIntent.getBroadcast(app, 0, intent(id).putExtra("at", at).putExtra("start", start),
                PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE)!!
            val clock = AlarmManager.ELAPSED_REALTIME_WAKEUP
            if (manager.canScheduleExactAlarms()) {
                try {
                    manager.setExactAndAllowWhileIdle(clock, at, pending)
                } catch (_: SecurityException) {
                    manager.setAndAllowWhileIdle(clock, at, pending)
                }
            } else manager.setAndAllowWhileIdle(clock, at, pending)
        }
        val callback = Runnable { cue(id, at, start) }
        callbacks[id] = at to callback
        // One more millisecond: the two clocks round differently, and a cue that comes early is not due yet.
        main.postDelayed(callback, (at - SystemClock.elapsedRealtime()).coerceAtLeast(0) + 1)
    }

    fun cancel(id: String) {
        callbacks.remove(id)?.second?.let(main::removeCallbacks)
        cancel(pending(id))
    }

    private fun pending(id: String) = PendingIntent.getBroadcast(app, 0, intent(id),
        PendingIntent.FLAG_NO_CREATE or PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE)

    private fun cancel(pending: PendingIntent?) {
        pending?.let {
            manager.cancel(it)
            it.cancel()
        }
    }

    private fun intent(id: String) = Intent(app, TimerReceiver::class.java)
        .setData(Uri.Builder().scheme("tinytools").authority("timer").appendPath(id).build())
}
