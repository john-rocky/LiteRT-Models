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

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import kotlin.math.abs

class AlignmentTest {
    private fun asset(name: String) = File("src/main/assets", name)
    private fun resource(name: String) = File("src/test/resources", name)
    private fun little(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    @Test fun pythonFixtures() {
        val tokenizer = EnglishTokenizer(asset("alignment.json").readText())
        val files = resource("").listFiles()!!.filter { it.extension == "json" }.sorted()
        assertEquals(10, files.size)
        for (file in files) {
            val f = JSONObject(file.readText())
            val targets = tokenizer.targets(f.getString("text"))
            val labels = f.getJSONArray("labels")
            assertEquals(labels.length(), targets.size)
            targets.forEachIndexed { i, target ->
                val ref = labels.getJSONArray(i)
                assertEquals(ref.getString(0), target.text)
                val ids = ref.getJSONArray(1)
                assertEquals(target.text, List(ids.length()) { ids.getInt(it) }, target.ids)
            }
            val cols = f.getJSONArray("columns")
            val index = (0 until cols.length()).associateBy { cols.getInt(it) }
            val logp = little(Base64.getDecoder().decode(f.getString("logp"))).asFloatBuffer()
            val frames = f.getInt("frames")
            assertEquals(((frames+7)/8)*index.size, logp.capacity())
            val actual = Ctc.align(targets, frames) { t, id -> logp[t*index.size + index.getValue(id)] }
            val chunks = f.getJSONArray("chunks")
            assertEquals(0, f.getJSONArray("unaligned").length())
            assertEquals(chunks.length(), actual.size)
            actual.forEachIndexed { i, word ->
                val chunk = chunks.getJSONObject(i)
                assertEquals(chunk.getString("text"), word.text)
                val time = chunk.getJSONArray("timestamp")
                assertEquals(time.getDouble(0), word.start!!, 1e-6)
                assertEquals(time.getDouble(1), word.end!!, 1e-6)
            }
            println(file.name + " ids and times matched for " + actual.size + " words")
        }
    }

    @Test fun denseRepeatedAndImpossible() {
        val a = Target("a", listOf(7))
        val b = Target("b", listOf(8))
        val punctuation = Target("!", emptyList())
        assertEquals(listOf(Word("a", 0.0, .04), Word("b", .04, .07)),
            Ctc.align(listOf(a,punctuation,b), 7) { _,_ -> 0f })
        assertEquals(listOf(Word("a", null, null), Word("a", null, null)),
            Ctc.align(listOf(a,a), 8) { _,_ -> error("too short") })
        assertEquals(listOf(Word("a", 0.0, .08), Word("a", .16, .19)),
            Ctc.align(listOf(a,a), 19) { _,_ -> 0f })
        assertTrue(Ctc.align(listOf(punctuation), 8) { _,_ -> 0f }.isEmpty())
    }

    @Test fun exporterFeatures() {
        val mel = Mel(asset("mel.bin").readBytes())
        fun compare(input: File) {
            val pcm = little(input.readBytes()).asShortBuffer()
            val x = FloatArray(pcm.remaining()) { pcm[it]/32768f }
            val y = mel.features(x)
            val expected = little(File(input.parent, input.nameWithoutExtension + ".mel").readBytes()).asFloatBuffer()
            val frames = expected.capacity()/128
            assertEquals(128 * 3000, y.size)
            var error = 0f
            var scaled = 0f
            var sum = 0.0
            for (i in y.indices) {
                val ref = if (i%3000 < frames) expected[i/3000*frames + i%3000] else 0f
                val delta = abs(y[i]-ref)
                error = maxOf(error, delta)
                scaled = maxOf(scaled, delta / (1f + abs(ref)))
                sum += delta
            }
            // Different FFT implementations round differently near the log floor.
            val mean = sum / (128 * (x.size / 160))
            println(input.name + " max abs = " + error + " scaled = " + scaled + " mean = " + mean)
            assertTrue(scaled <= 1e-4f && mean < 1e-6)
            if (frames == 3000) {
                val bytes = ByteArray(y.size * 4)
                little(bytes).asFloatBuffer().put(y)
                File("build/jvm-mel").apply { mkdirs() }.resolve(input.nameWithoutExtension + ".bin").writeBytes(bytes)
            }
        }
        compare(resource("short.pcm"))
        System.getenv("FULL_MEL_DIR")?.let { dir ->
            val clips = File(dir).listFiles()!!.filter { it.extension == "pcm" }
            assertEquals(10, clips.size)
            clips.sorted().forEach(::compare)
        }
    }
}
