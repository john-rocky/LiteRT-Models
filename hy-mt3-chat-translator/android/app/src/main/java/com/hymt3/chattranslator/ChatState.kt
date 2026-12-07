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

package com.hymt3.chattranslator

/** A bubble owns its source, target and result even if another share arrives mid-translation. */
internal class Bubble(val original: String, val source: Language, val target: Language) {
  val outgoing get() = source == Language.ENGLISH
  var translated = ""
    private set
  var totalMs: Long? = null
    private set
  var error: String? = null
    private set

  var waitingForFirstToken = false
    private set

  fun startTranslation() {
    translated = ""
    waitingForFirstToken = true
  }

  fun stream(text: String) {
    translated = text
    if (text.isNotEmpty()) waitingForFirstToken = false
  }

  fun finish(text: String, elapsed: Long) {
    translated = text
    waitingForFirstToken = false
    totalMs = elapsed
  }

  fun fail(reason: String) {
    translated = ""
    waitingForFirstToken = false
    error = reason
  }
}

internal class ChatState {
  val bubbles = mutableListOf<Bubble>()

  fun incoming(shared: String, language: Language): Bubble? =
    add(SharedText.withoutTrailingLink(shared), language, Language.ENGLISH)

  fun outgoing(reply: String, language: Language): Bubble? =
    add(reply, Language.ENGLISH, language)

  private fun add(text: String, source: Language, target: Language): Bubble? =
    if (text.isBlank()) null else Bubble(text, source, target).also(bubbles::add)
}

internal fun sendEnabled(ready: Boolean, taking: Boolean, draft: CharSequence) =
  ready && (taking || draft.isNotBlank())

internal fun takeRecord(bubble: Bubble, translation: Translation, engine: EngineReady) = mapOf(
  "direction" to if (bubble.outgoing) "en-zh" else "zh-en",
  "characters" to bubble.original.codePointCount(0, bubble.original.length),
  "first_token_ms" to translation.firstTokenMs,
  "total_ms" to translation.totalMs,
  "tokens" to translation.outputTokens,
  "text" to translation.text,
  "backend" to engine.backend,
  "engine_ready_ms" to engine.elapsedMs,
)
