/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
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

package com.google.ai.edge.examples.text_to_speech_tiny_voca

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.Reader
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class TinyVocaInstrumentedTest {
  private val instrumentation get() = InstrumentationRegistry.getInstrumentation()

  @Test
  fun phonemizerMatchesOracles() {
    val target = instrumentation.targetContext
    val frontend = loadFrontend(target.assets)
    val bundled = mapOf("kit.jsonl" to 32, "tricky.jsonl" to 227, "numbers.jsonl" to 300, "js.jsonl" to 10)
    val failures = mutableListOf<String>()

    fun test(name: String, reader: Reader, expectedCount: Int? = null) {
      val result = reader.use { frontend.selfTest(it) }
      if (result.texts <= 0 || (expectedCount != null && result.texts != expectedCount)) {
        failures += "$name has ${result.texts} texts, expected ${expectedCount ?: "at least one"}."
      }
      if (result.differences > 0) {
        failures += "$name has ${result.differences} differences. First: ${result.firstDifferences.first()}"
      }
      Log.i(TAG, "$name: ${result.texts} texts, ${result.differences} differences")
    }

    for ((name, count) in bundled) {
      test("bundled/$name", instrumentation.context.assets.open(name).bufferedReader(Charsets.UTF_8), count)
    }
    val oracleDirectory = File(target.filesDir, "oracle")
    if (oracleDirectory.exists()) {
      val files = checkNotNull(oracleDirectory.listFiles()) { "Cannot list files/oracle." }
      for (file in files.filter { it.isFile && it.extension == "jsonl" }.sortedBy { it.name }) {
        test("files/oracle/${file.name}", file.bufferedReader(Charsets.UTF_8))
      }
    }
    assertEquals(failures.joinToString("\n"), 0, failures.size)
  }

  @Test
  fun synthesizesOneSentenceOnCpu() {
    val assets = instrumentation.targetContext.assets
    val frontend = loadFrontend(assets)
    val speech = TinyVocaModel.load(assets).use { model ->
      SpeechPipeline(frontend, model::run).speak("Ticket 42.", Voice.F2)
    }
    val utterance = speech.utterances.single()
    assertTrue(utterance.totalFrames in 1..MAX_FRAMES)
    assertEquals(utterance.totalFrames * HOP, speech.pcm.size)
    assertTrue(speech.pcm.all(Float::isFinite))
    assertTrue(speech.pcm.any { it != 0f })
    Log.i(TAG, "${utterance.totalFrames} frames, ${utterance.audioSeconds} s, ${utterance.modelMillis} ms model")
  }

  companion object {
    private const val TAG = "TinyVocaTest"
  }
}
