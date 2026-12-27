package io.github.johnrocky.whosaidwhat

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import java.io.IOException
import kotlin.math.roundToLong

class Player(private val sound: Sound, private val onPosition: (Float) -> Unit, private val onEnd: (Boolean) -> Unit) {
    private val main = Handler(Looper.getMainLooper())
    private var current: Playback? = null
    private var lastPosition = 0L
    private var closed = false

    @get:Synchronized
    val playing: Boolean get() = current?.ended == false

    @get:Synchronized
    val position: Float get() = (current?.takeUnless { it.ended }?.frame() ?: lastPosition) / RATE.toFloat()

    @Synchronized
    fun play(from: Float, only: List<ClosedFloatingPointRange<Float>>? = null) {
        check(!closed)
        val start = frameAt(from)
        pause()
        val pieces = mutableListOf<Piece>()
        if (only == null) {
            if (start < sound.samples) pieces += Piece(start, sound.samples, 0)
        } else {
            for (range in only) {
                val first = maxOf(start, frameAt(range.start))
                val end = frameAt(range.endInclusive)
                if (first >= end) continue
                val last = pieces.lastOrNull()
                if (last != null && first <= last.end) {
                    last.end = maxOf(last.end, end)
                } else {
                    pieces += Piece(first, end, last?.outputEnd ?: 0)
                }
            }
        }
        lastPosition = pieces.firstOrNull()?.start ?: start
        val playback = Playback(pieces, lastPosition, only != null)
        current = playback
        val tick = object : Runnable {
            override fun run() {
                synchronized(this@Player) {
                    if (current !== playback || playback.ended) return
                    onPosition(position)
                    if (current === playback && !playback.ended) main.postDelayed(this, 50)
                }
            }
        }
        main.postDelayed(tick, 50)
        Thread({ run(playback) }, "Sound playback").start()
    }

    @Synchronized
    fun pause() {
        val playback = current ?: return
        current = null
        try {
            playback.track?.pause()
        } catch (_: RuntimeException) {
            // The output may already have lost its device.
        }
        if (!playback.ended) lastPosition = playback.frame()
    }

    @Synchronized
    fun close() {
        closed = true
        pause()
    }

    private fun frameAt(seconds: Float): Long = (seconds.toDouble() * RATE).roundToLong().coerceIn(0, sound.samples)

    private fun run(playback: Playback) {
        var track: AudioTrack? = null
        var ended = false
        try {
            if (playback.pieces.isEmpty()) {
                ended = true
                return
            }
            val minBytes = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val output = AudioTrack.Builder()
                .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(maxOf(minBytes, 3200))
                .build()
            track = output
            synchronized(this) {
                if (current !== playback) return
                // A short clip can end before the default buffer threshold.
                output.setStartThresholdInFrames(1)
                output.play()
                playback.track = output
            }
            ended = stream(playback, output)
        } catch (_: IOException) {
            // A read failure ends playback before the natural end.
        } catch (_: RuntimeException) {
            // AudioTrack can fail to start or lose its device.
        } finally {
            try {
                synchronized(this) {
                    if (current === playback) {
                        lastPosition = if (ended) playback.pieces.lastOrNull()?.end ?: playback.start else playback.frame()
                        playback.ended = true
                        main.post {
                            synchronized(this) {
                                if (current === playback) {
                                    onPosition(position)
                                    if (current === playback) {
                                        current = null
                                        onEnd(ended)
                                    }
                                }
                            }
                        }
                    }
                    playback.track = null
                }
            } finally {
                track?.release()
            }
        }
    }

    private fun stream(playback: Playback, track: AudioTrack): Boolean {
        val buffer = ShortArray(800)
        for (piece in playback.pieces) {
            var start = piece.start
            while (start < piece.end) {
                val count = minOf(buffer.size.toLong(), piece.end - start).toInt()
                if (sound.readShorts(start, buffer, count) != count) return false
                if (playback.fade) {
                    for (i in 0 until count) {
                        val frame = start + i
                        val gain = minOf(80L, frame - piece.start, piece.end - 1 - frame).toInt()
                        buffer[i] = (buffer[i] * gain / 80).toShort()
                    }
                }
                var written = 0
                while (written < count) {
                    val n = synchronized(this) {
                        if (current !== playback) return false
                        track.write(buffer, written, count - written, AudioTrack.WRITE_NON_BLOCKING)
                    }
                    if (n < 0) return false
                    if (n == 0) Thread.sleep(5)
                    written += n
                }
                start += count
            }
        }
        // Wait for the head to reach the last sample already queued to AudioTrack.
        val end = playback.pieces.last().outputEnd
        while (true) {
            synchronized(this) {
                if (current !== playback) return false
                if (playback.framesPlayed() >= end) return true
            }
            Thread.sleep(5)
        }
    }

    private class Piece(val start: Long, var end: Long, val offset: Long) {
        val outputEnd: Long get() = offset + end - start
    }

    private class Playback(val pieces: List<Piece>, val start: Long, val fade: Boolean) {
        var track: AudioTrack? = null
        var ended = false
        private var heard = 0L
        private var pieceIndex = 0

        fun framesPlayed(): Long {
            val head = track?.playbackHeadPosition ?: return heard
            heard = maxOf(heard, head.toLong() and 0xFFFFFFFFL)
            return heard
        }

        fun frame(): Long {
            if (pieces.isEmpty()) return start
            val frames = try {
                framesPlayed()
            } catch (_: RuntimeException) {
                heard
            }
            while (pieceIndex < pieces.lastIndex && frames > pieces[pieceIndex].outputEnd) pieceIndex++
            val piece = pieces[pieceIndex]
            return piece.start + (frames - piece.offset).coerceIn(0, piece.end - piece.start)
        }
    }

    private companion object {
        const val RATE = 16000
    }
}
