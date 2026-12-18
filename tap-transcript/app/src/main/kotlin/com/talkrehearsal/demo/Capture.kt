/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.talkrehearsal.demo

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

internal class Capture {
    @Volatile var stopping = false

    // MainActivity requests RECORD_AUDIO immediately before starting microphone capture.
    @SuppressLint("MissingPermission")
    fun run(frame: (Int, Float) -> Unit): FloatArray {
        val target = LIMIT
        val result = FloatArray(target)
        val block = ShortArray(640)
        val recorder = kotlin.run {
            val minBytes = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            check(minBytes > 0) { "16 kHz microphone capture is unavailable" }
            AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, max(minBytes, block.size * 4))
        }
        var offset = 0
        try {
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                "Microphone failed to start"
            }
            while (!stopping && offset < target) {
                val count = min(block.size, target - offset)
                val n = recorder.read(block, 0, count, AudioRecord.READ_BLOCKING)
                check(n > 0) { "Microphone read failed" }
                for (i in 0 until n) result[offset + i] = block[i] / 32768f
                var peak = 0f
                for (i in offset until offset + n) peak = max(peak, abs(result[i]))
                offset += n
                frame(offset, peak)
            }
        } finally {
            try {
                if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) recorder.stop()
            } finally { recorder.release() }
        }
        return if (offset == target) result else result.copyOf(offset)
    }
}
