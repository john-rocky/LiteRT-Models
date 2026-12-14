package com.voiceisolator

import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.SystemClock
import android.util.Log
import android.view.View
import java.io.File

/** Manual listening uses the player position. Silent playback, used for screen recordings, follows the monotonic clock. */
internal class Playback(private val view: View, private val head: (Float?) -> Unit,
                        private val error: (String) -> Unit) {
    private var playing: File? = null
    private var tick: Runnable? = null
    private var player: MediaPlayer? = null

    fun silent(file: File, duration: Double): Long {
        stop()
        require(duration > 0)
        playing = file
        val epoch = System.currentTimeMillis()
        val start = SystemClock.elapsedRealtimeNanos()
        Log.i("VoiceIsolator","PLAY_START $epoch ${file.absolutePath}")
        track { ((SystemClock.elapsedRealtimeNanos()-start)/1e9/duration).toFloat() }
        return epoch
    }
    private fun track(position: () -> Float) {
        val loop = object: Runnable {
            override fun run() {
                if (tick !== this) return
                val fraction = position().coerceIn(0f,1f)
                head(fraction)
                if (fraction < 1f) view.postDelayed(this,16L) else stop()
            }
        }
        tick = loop
        loop.run()
    }
    fun toggle(mode: TakeMode, file: File, seconds: Double) {
        val same = playing == file
        stop()
        if (same) return
        if (mode.blocksPlayer) {
            if (mode.silentPlay) silent(file,seconds)
            return
        }
        try {
            playing = file
            val media = MediaPlayer()
            player = media
            media.setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
            media.setDataSource(file.path)
            media.setOnCompletionListener { stop() }
            media.setOnErrorListener { _,_,_ -> stop(); error("Playback failed"); true }
            media.setOnPreparedListener {
                if (it === player) {
                    it.start()
                    track { it.currentPosition.toFloat()/it.duration.coerceAtLeast(1) }
                }
            }
            media.prepareAsync()
        } catch (e: Exception) {
            stop()
            error(e.message ?: "Playback failed")
        }
    }
    fun stop() {
        tick?.let { view.removeCallbacks(it) }
        tick=null
        player?.release()
        player=null
        playing=null
        head(null)
    }
}
