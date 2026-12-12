package com.talkrehearsal.demo

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

internal class Capture {
    @Volatile var stopping = false

    // MainActivity requests RECORD_AUDIO immediately before starting microphone capture.
    @SuppressLint("MissingPermission")
    fun run(fake: FloatArray?, frame: (Int, Float) -> Unit): FloatArray {
        val target = fake?.size ?: LIMIT
        val result = FloatArray(target)
        val block = ShortArray(640)
        val recorder = if (fake == null) {
            val minBytes = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            check(minBytes > 0) { "16 kHz microphone capture is unavailable" }
            AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, max(minBytes, block.size * 4))
        } else null
        var offset = 0
        try {
            recorder?.startRecording()
            check(recorder == null || recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                "Microphone failed to start"
            }
            val start = SystemClock.elapsedRealtime()
            while (!stopping && offset < target) {
                val count = min(block.size, target - offset)
                val n = if (fake != null) {
                    SystemClock.sleep(max(0L, start + (offset + count) * 1000L / RATE - SystemClock.elapsedRealtime()))
                    fake.copyInto(result, offset, offset, offset + count)
                    count
                } else {
                    val read = recorder!!.read(block, 0, count, AudioRecord.READ_BLOCKING)
                    check(read > 0) { "Microphone read failed ($read)" }
                    for (i in 0 until read) result[offset + i] = block[i] / 32768f
                    read
                }
                var peak = 0f
                for (i in offset until offset + n) peak = max(peak, abs(result[i]))
                offset += n
                frame(offset, peak)
            }
        } finally {
            try {
                if (recorder?.recordingState == AudioRecord.RECORDSTATE_RECORDING) recorder.stop()
            } finally { recorder?.release() }
        }
        check(offset > 0) { "Take was empty" }
        return if (offset == target) result else result.copyOf(offset)
    }
}
