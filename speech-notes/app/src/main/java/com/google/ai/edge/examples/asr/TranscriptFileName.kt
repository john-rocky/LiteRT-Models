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

private const val MAX_TRANSCRIPT_STEM_LENGTH = 100
private val unsafeFilenameCharacters = Regex("""[\\/:*?"<>|\p{Cc}]""")

/** Suggests a plain-text filename from the display name of the transcript's audio source. */
internal fun suggestedTranscriptFileName(audioDisplayName: String?): String {
  val stem =
    audioDisplayName.orEmpty().substringBeforeLast('.')
      .replace(unsafeFilenameCharacters, "_")
      .ifBlank { "transcript" }
  val length = minOf(stem.codePointCount(0, stem.length), MAX_TRANSCRIPT_STEM_LENGTH)
  return stem.substring(0, stem.offsetByCodePoints(0, length)) + ".txt"
}
