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
 *
 * Changed for Who Said What: without the measures of how sure each token was.
 */

package io.github.johnrocky.whosaidwhat.speech

/** The prediction and joint networks of an RNN-T decoder, with the prediction state they carry. */
interface RnntNetworks {
  /** Sets the prediction network's state (h, c) to zeros. */
  fun resetState()

  /** Runs the prediction network on [token] from the current state; the result becomes current. */
  fun predict(token: Int)

  /**
   * Returns the joint network's logits for the current prediction output and the encoder frame
   * [frameIndex] (counted in the chunk) of [encoderFrames], frame-major.
   */
  fun joint(encoderFrames: FloatArray, frameIndex: Int): FloatArray
}

/** One emitted token: its id and its encoder frame (counted from the start of the utterance). */
data class EmittedToken(val id: Int, val frame: Int)

/**
 * Greedy RNN-T decoding as in the nemotron-3.5-asr-streaming-0.6b model card: start from
 * predict(blank) with zero state; for each encoder frame take the arg-max of the joint logits; a
 * blank moves to the next frame, any other token is emitted and fed to the prediction network;
 * after [maxSymbolsPerFrame] tokens on one frame, move to the next frame. The state runs on across
 * chunks.
 */
class RnntGreedyDecoder(
  private val networks: RnntNetworks,
  private val blankId: Int,
  private val maxSymbolsPerFrame: Int = 10,
) {
  /** Starts an utterance: zero state, then predict(blank). */
  fun start() {
    networks.resetState()
    networks.predict(blankId)
  }

  /**
   * Decodes [numFrames] encoder frames of one chunk; [firstFrame] is the utterance frame index of
   * the chunk's first frame. Returns the tokens emitted, in order.
   */
  fun decodeChunk(encoderFrames: FloatArray, numFrames: Int, firstFrame: Int): List<EmittedToken> {
    val tokens = mutableListOf<EmittedToken>()
    for (f in 0 until numFrames) {
      for (symbol in 0 until maxSymbolsPerFrame) {
        val best = argmax(networks.joint(encoderFrames, f))
        if (best == blankId) break
        tokens.add(EmittedToken(best, firstFrame + f))
        networks.predict(best)
      }
    }
    return tokens
  }

  companion object {
    /** The index of the first maximum; a NaN counts as the maximum (as numpy.argmax). */
    fun argmax(values: FloatArray): Int {
      var best = 0
      var bestValue = values[0]
      if (bestValue.isNaN()) return 0
      for (i in 1 until values.size) {
        val v = values[i]
        if (v.isNaN()) return i
        if (v > bestValue) {
          bestValue = v
          best = i
        }
      }
      return best
    }
  }
}
