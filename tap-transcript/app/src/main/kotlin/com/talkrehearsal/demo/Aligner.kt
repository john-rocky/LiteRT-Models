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

import android.content.res.AssetManager
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.ln

internal class Aligner(assets: AssetManager, file: File) : Closeable {
    private val tokenizer = EnglishTokenizer(assets.open("alignment.json").bufferedReader().use { it.readText() })
    private val mel = Mel(assets.open("mel.bin").use { it.readBytes() })
    private val model = FileInputStream(file).channel.use {
        it.map(FileChannel.MapMode.READ_ONLY, 0L, it.size())
    }
    private val input = ByteBuffer.allocateDirect(128 * 3000 * 4).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(375 * Ctc.CLASSES * 4).order(ByteOrder.nativeOrder())
    private val runtime = Interpreter(model, Interpreter.Options().setNumThreads(4))

    fun align(pcm: FloatArray, text: String): List<Word> {
        val targets = tokenizer.targets(text)
        if (targets.isEmpty()) return emptyList()
        val frames = pcm.size / 160
        input.clear()
        input.asFloatBuffer().put(mel.features(pcm))
        output.clear()
        runtime.run(input, output)
        output.rewind()
        val scores = output.asFloatBuffer()
        val normalizers = FloatArray((frames + 7) / 8) { t ->
            val offset = t * Ctc.CLASSES
            var peak = Float.NEGATIVE_INFINITY
            for (i in 0 until Ctc.CLASSES) peak = maxOf(peak, scores[offset + i])
            var sum = 0.0
            for (i in 0 until Ctc.CLASSES) sum += exp((scores[offset+i]-peak).toDouble())
            peak + ln(sum).toFloat()
        }
        return Ctc.align(targets, frames) { t, id -> scores[t*Ctc.CLASSES+id] - normalizers[t] }
    }

    override fun close() = runtime.close()
}
