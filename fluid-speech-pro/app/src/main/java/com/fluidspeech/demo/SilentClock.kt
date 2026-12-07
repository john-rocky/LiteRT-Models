package com.fluidspeech.demo

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log

/** A media-free timebase for picture editing. Epochs align clips, monotonic time drives the UI. */
internal class SilentClock(private val show: (Long) -> Unit, private val ended: () -> Unit = {}) {
    private val handler = Handler(Looper.getMainLooper())
    private var path = ""
    private var length = 0L
    private var offset = 0L
    private var anchor = 0L
    private val tick =
        object : Runnable {
            override fun run() {
                val sample =
                    (offset + (SystemClock.elapsedRealtime() - anchor) * 16).coerceAtMost(length)
                show(sample)
                if (sample < length) handler.postDelayed(this, 80) else ended()
            }
        }

    fun start(file: String, samples: Long) {
        stop()
        path = file
        length = samples
        offset = 0
        anchor = SystemClock.elapsedRealtime()
        Log.i("FluidSpeech", "PLAY_START ${System.currentTimeMillis()} $file")
        handler.post(tick)
    }

    fun seek(sample: Long) {
        if (path.isEmpty()) return
        handler.removeCallbacks(tick)
        offset = sample.coerceIn(0, length)
        anchor = SystemClock.elapsedRealtime()
        Log.i("FluidSpeech", "PLAY_SEEK ${System.currentTimeMillis()} $offset $path")
        handler.post(tick)
    }

    fun stop() {
        handler.removeCallbacks(tick)
        path = ""
    }
}
