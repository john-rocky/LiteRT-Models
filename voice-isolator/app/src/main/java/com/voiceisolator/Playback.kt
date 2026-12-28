package com.voiceisolator

import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.SystemClock
import android.util.Log
import android.view.View
import java.io.File

/** Manual listening uses the player position. Silent playback, used for screen recordings, follows the monotonic clock. */
internal class Playback(private val view: View, private val head: (Track?, Float?) -> Unit,
                        private val error: (String) -> Unit) {
    var playing: Track? = null
        private set
    private var tick: Runnable? = null
    private var player: MediaPlayer? = null

    fun silent(file: File, duration: Double, track: Track = Track.VOICE): Long {
        stop()
        require(duration > 0)
        playing = track
        val epoch = System.currentTimeMillis()
        val start = SystemClock.elapsedRealtimeNanos()
        Log.i("VoiceIsolator","PLAY_START $epoch ${file.absolutePath}")
        followPosition { ((SystemClock.elapsedRealtimeNanos()-start)/1e9/duration).toFloat() }
        return epoch
    }
    private fun followPosition(position: () -> Float) {
        val loop = object: Runnable {
            override fun run() {
                if (tick !== this) return
                val fraction = position().coerceIn(0f,1f)
                head(playing, fraction)
                if (fraction < 1f) view.postDelayed(this,16L) else stop()
            }
        }
        tick = loop
        loop.run()
    }
    fun toggle(mode: TakeMode, track: Track, file: File, seconds: Double) {
        val same = playing == track
        stop()
        if (same) return
        if (mode.blocksPlayer) {
            if (mode.silentPlay) silent(file, seconds, track)
            return
        }
        try {
            playing = track
            val media = MediaPlayer()
            player = media
            media.setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
            media.setDataSource(file.path)
            media.setOnCompletionListener { if (it === player) stop() }
            media.setOnErrorListener { source, _, _ ->
                if (source === player) { stop(); error("Playback failed") }
                true
            }
            media.setOnPreparedListener {
                if (it === player) {
                    it.start()
                    followPosition { it.currentPosition.toFloat()/it.duration.coerceAtLeast(1) }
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
        head(null, null)
    }
}
