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

import org.junit.Assert.*
import org.junit.Test

class ChatStateTest {
  @Test fun sharedSelectionBecomesOneIncomingBubble() {
    val chat = ChatState()
    val bubble = chat.incoming("“明天见。”\nhttps://example.com", Language.CHINESE)
    assertSame(bubble, chat.bubbles.single())
    assertEquals("明天见。", bubble!!.original)
    assertEquals(Language.ENGLISH, bubble.target)
    assertFalse(bubble.outgoing)
  }

  @Test fun outgoingKeepsItsEnglishWhileAnotherShareArrives() {
    val chat = ChatState()
    val sent = chat.outgoing("See you tomorrow.", Language.CHINESE)!!
    sent.stream("明天")
    val received = chat.incoming("好的", Language.CHINESE)!!
    sent.finish("明天见。", 2820)
    assertEquals("See you tomorrow.", sent.original)
    assertEquals("明天见。", sent.translated)
    assertEquals(2820L, sent.totalMs)
    assertEquals("", received.translated)
  }

  @Test fun failedTranslationKeepsOriginalWithExplanation() {
    val bubble = ChatState().incoming("押金", Language.CHINESE)!!
    bubble.stream("de")
    bubble.fail("Translation could not finish. Try again.")
    assertEquals("押金", bubble.original)
    assertEquals("", bubble.translated)
    assertEquals("Translation could not finish. Try again.", bubble.error)
    assertNull(bubble.totalMs)
  }

  @Test fun composerKeepsItsEnabledLookThroughTheTake() {
    for (draft in listOf("", "Y", "Yes.")) assertTrue(sendEnabled(true, true, draft))
    assertFalse(sendEnabled(false, false, "Yes."))
    assertFalse(sendEnabled(true, false, " "))
    assertTrue(sendEnabled(true, false, "Yes."))
  }

  @Test fun indicatorRunsOnlyBetweenStartingAndReceivingText() {
    val bubble = ChatState().incoming("钥匙", Language.CHINESE)!!
    assertFalse(bubble.waitingForFirstToken)
    bubble.startTranslation()
    assertTrue(bubble.waitingForFirstToken)
    bubble.stream("")
    assertTrue(bubble.waitingForFirstToken)
    bubble.stream("K")
    assertFalse(bubble.waitingForFirstToken)
    bubble.finish("Keys", 230)
    assertEquals("Keys", bubble.translated)
    assertFalse(bubble.waitingForFirstToken)
  }

  @Test fun errorBeforeFirstTokenEndsTheIndicator() {
    val bubble = ChatState().outgoing("Keys", Language.CHINESE)!!
    bubble.startTranslation()
    bubble.fail("Too long")
    assertFalse(bubble.waitingForFirstToken)
    assertEquals("Too long", bubble.error)
  }

  @Test fun successfulBackendOpensOnce() {
    for (gpu in listOf(true, false)) {
      val attempts = mutableListOf<Boolean>()
      val ready = openBackend(gpu) { attempts.add(it) }
      assertEquals(listOf(gpu), attempts)
      assertEquals(if (gpu) "GPU" else "CPU", ready.backend)
      assertTrue(ready.elapsedMs >= 0)
    }
  }

  @Test fun bothTakeRowsRecordTheSuccessfulFallbackAndAllTurnFields() {
    val attempts = mutableListOf<Boolean>()
    val ready = openBackend(true) { gpu ->
      attempts.add(gpu)
      if (gpu) error("GPU unavailable")
    }
    assertEquals(listOf(true, false), attempts)
    assertEquals("CPU", ready.backend)
    val chat = ChatState()
    val incoming = chat.incoming("钥匙🔑", Language.CHINESE)!!
    val outgoing = chat.outgoing("Key", Language.CHINESE)!!
    for ((bubble, direction, count) in listOf(Triple(incoming, "zh-en", 3), Triple(outgoing, "en-zh", 3))) {
      val result = Translation(if (bubble.outgoing) "钥匙" else "Key", 2, 37, 70)
      assertEquals(mapOf(
        "direction" to direction, "characters" to count, "first_token_ms" to 37L,
        "total_ms" to 70L, "tokens" to 2, "text" to result.text,
        "backend" to "CPU", "engine_ready_ms" to ready.elapsedMs
      ), takeRecord(bubble, result, ready))
    }
  }

  @Test fun failedCpuOpenPropagatesTheError() {
    val attempts = mutableListOf<Boolean>()
    val result = runCatching {
      openBackend(false) { gpu ->
        attempts.add(gpu)
        error("Could not initialize CPU")
      }
    }
    assertEquals(listOf(false), attempts)
    assertEquals("Could not initialize CPU", result.exceptionOrNull()?.message)
  }

  @Test fun exampleTypesEachCharacterThenPressesReleasesAndClicksOnce() {
    var now = 0L
    val events = mutableListOf<Pair<Long, String>>()
    val scheduled = ArrayDeque<() -> Unit>()
    playTakeReply("Yes",
      after = { delay, action -> scheduled.addLast { now += delay; action() } },
      type = { events.add(now to it.toString()) },
      press = { events.add(now to if (it) "down" else "up") },
      send = { events.add(now to "click") },
    )
    while (scheduled.isNotEmpty()) scheduled.removeFirst()()
    assertEquals(listOf(
      1500L to "Y", 1565L to "e", 1630L to "s",
      1630L to "down", 1780L to "up", 1780L to "click",
    ), events)
  }
}
