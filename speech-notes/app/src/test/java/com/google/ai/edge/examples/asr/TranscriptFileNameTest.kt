/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.examples.asr

import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class TranscriptFileNameTest {

  @Test
  fun wavNameUsesAudioStem() {
    assertEquals("JFK_Rice_1962_moon.txt", suggestedTranscriptFileName("JFK_Rice_1962_moon.wav"))
  }

  @Test
  fun nameWithoutExtensionKeepsWholeStem() {
    assertEquals("lecture.txt", suggestedTranscriptFileName("lecture"))
  }

  @Test
  fun multipleDotsKeepEarlierSuffixes() {
    assertEquals("lecture.part.2.txt", suggestedTranscriptFileName("lecture.part.2.wav"))
  }

  @Test
  fun unsafeCharactersAreReplaced() {
    assertEquals(
      "rec____________ording.txt",
      suggestedTranscriptFileName("rec\\/:*?\"<>|\u0000\n\u007Fording.wav"),
    )
  }

  @Test
  fun emptyOrMissingNameUsesFallback() {
    assertEquals("transcript.txt", suggestedTranscriptFileName(""))
    assertEquals("transcript.txt", suggestedTranscriptFileName(null))
  }

  @Test
  fun longNameKeepsAtMost100StemCharacters() {
    assertEquals("a".repeat(100) + ".txt", suggestedTranscriptFileName("a".repeat(110) + ".wav"))

    val prefix = "a".repeat(99)
    assertEquals("$prefix🎙.txt", suggestedTranscriptFileName("$prefix🎙🎙.wav"))
  }
}
