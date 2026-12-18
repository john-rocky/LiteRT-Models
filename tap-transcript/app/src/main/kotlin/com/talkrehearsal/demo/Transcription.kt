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

import android.content.Context
import android.os.SystemClock.elapsedRealtime
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs

internal class Problem(message: String, cause: Throwable? = null) : Exception(message, cause)

internal data class Take(val audio: File, val words: List<Word>, val report: JSONObject)

/** All model calls run on MainActivity's single worker, including across Activity recreation. */
internal object Transcription {
    private var loaded = false
    private const val EMPTY = "No speech detected. Record again or choose a different WAV."

    fun run(context: Context, model: Models, pcm: FloatArray, inputMs: Long, modelMs: Long,
            progress: (String) -> Unit): Take {
        val cuts = Chunks.boundaries(pcm)
        val words = mutableListOf<Word>()
        val pieces = mutableListOf<String>()
        var transcribeMs = 0L
        var alignMs = 0L
        val loadAt = elapsedRealtime()
        progress("Loading speech models…")
        val aligner = try {
            Aligner(context.assets, model.aligner)
        } catch (e: Exception) {
            throw Problem("Cannot open the aligner. Restart the app to verify it.", e)
        }
        aligner.use {
            if (!loaded) {
                val cache = File(context.filesDir, "omni-cache")
                check(cache.isDirectory || cache.mkdirs())
                NativeEngine.load(model.speech.absolutePath, cache.absolutePath)
                loaded = true
            }
            val loadMs = elapsedRealtime() - loadAt
            for (i in 0 until cuts.lastIndex) {
                val audio = pcm.copyOfRange(cuts[i], cuts[i+1])
                if (audio.size < 320 || audio.none { abs(it) > .0001f }) continue
                val part = "${i + 1} of ${cuts.lastIndex}"
                progress("Transcribing · $part")
                val start = elapsedRealtime()
                val text = NativeEngine.transcribe(audio).trim()
                transcribeMs += elapsedRealtime() - start
                if (text.isEmpty()) continue
                pieces.add(text)
                progress("Finding word times · $part")
                val at = elapsedRealtime()
                words += aligner.align(audio, text).map { it.shifted(cuts[i].toDouble() / RATE) }
                alignMs += elapsedRealtime() - at
            }
            if (words.isEmpty()) throw Problem(EMPTY)
            val file = File.createTempFile("take-", ".wav", context.cacheDir)
            try {
                writeWave(file, pcm)
                val array = JSONArray()
                for (word in words) array.put(JSONObject().put("text", word.text)
                    .put("start", word.start ?: JSONObject.NULL).put("end", word.end ?: JSONObject.NULL))
                val report = JSONObject().put("text", pieces.joinToString(" ")).put("words", array)
                    .put("audio_seconds", pcm.size.toDouble() / RATE)
                    .put("cuts_s", JSONArray(cuts.map { it.toDouble() / RATE }))
                    .put("model_ms", modelMs).put("input_ms", inputMs).put("load_ms", loadMs)
                    .put("transcribe_ms", transcribeMs).put("align_ms", alignMs)
                return Take(file, words, report)
            } catch (e: Exception) {
                file.delete()
                throw e
            }
        }
    }

    fun checkAudio(pcm: FloatArray) {
        if (pcm.size < 320 || pcm.none { abs(it) > .0001f }) throw Problem(EMPTY)
    }
}
