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
 * Changed for Who Said What: the CPU form only, read from the speech recognition sample of google-ai-edge/litert-samples.
 */

package io.github.johnrocky.whosaidwhat.speech

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import java.io.File

/**
 * litert-community/nemotron-3.5-asr-streaming-0.6b on the phone's CPU, as its card describes it: each chunk of 320 ms of new
 * sound goes through the mel graph, the pre-encoder and the conformer, whose caches are carried from chunk to chunk, and greedy
 * RNN-T decoding turns its 4 frames into tokens.
 */
class SpeechModel(folder: File) : AutoCloseable {
  private val env = Environment.create()
  private val mel = load(folder, MEL)
  private val pre = load(folder, PRE)
  private val conformer = load(folder, CONFORMER, if (halfFloats) FP16 else null)
  private val decoder = load(folder, DECODER)

  private val melFirstIn = mapOf("pcm" to mel.createInputBuffer("pcm", "mel_first"))
  private val melFirstOut = mapOf("mel" to mel.createOutputBuffer("mel", "mel_first"))
  private val melIn = mapOf("pcm" to mel.createInputBuffer("pcm", "mel"))
  private val melOut = mapOf("mel" to mel.createOutputBuffer("mel", "mel"))

  // The caches of a graph live in two sets of buffers that change places after every chunk, so nothing is copied.
  private val preFirstIn = pre.createInputBuffer("mel", "pre_first")
  private val preIn = pre.createInputBuffer("mel", "pre")
  private val preOut = pre.createOutputBuffer("embeds", "pre")
  private val preCaches = listOf(PRE_IN.map { pre.createInputBuffer(it, "pre") }, PRE_OUT.map { pre.createOutputBuffer(it, "pre") })

  private val conformerIn = conformer.createInputBuffer("x", "conformer")
  private val maskIn = conformer.createInputBuffer("neg_mask", "conformer")
  private val languageIn = conformer.createInputBuffer("one_hot", "conformer")
  private val conformerOut = conformer.createOutputBuffer("enc_proj", "conformer")
  private val cacheSizes = CACHE_IN.map { conformer.getInputTensorType(it, "conformer").numElements }
  private val caches =
    listOf(CACHE_IN.map { conformer.createInputBuffer(it, "conformer") }, CACHE_OUT.map { conformer.createOutputBuffer(it, "conformer") })

  private val networks =
    object : RnntNetworks {
      private val tokenIn = decoder.createInputBuffer("token", "predict")
      private val predicted = decoder.createOutputBuffer("dec_out", "predict")
      private val frameIn = decoder.createInputBuffer("enc_frame", "joint")
      private val jointIn = mapOf("dec_out" to predicted, "enc_frame" to frameIn)
      private val jointOut = mapOf("logits" to decoder.createOutputBuffer("logits", "joint"))
      private val states =
        listOf(
          listOf("h", "c").map { decoder.createInputBuffer(it, "predict") },
          listOf("h_out", "c_out").map { decoder.createOutputBuffer(it, "predict") },
        )
      private val stateSize = decoder.getInputTensorType("h", "predict").numElements
      private val frameSize = decoder.getInputTensorType("enc_frame", "joint").numElements
      private var now = 0

      override fun resetState() = states[now].forEach { it.writeFloat(FloatArray(stateSize)) }

      override fun predict(token: Int) {
        tokenIn.writeInt(intArrayOf(token))
        val (h, c) = states[now]
        val (hOut, cOut) = states[1 - now]
        decoder.run(mapOf("token" to tokenIn, "h" to h, "c" to c), mapOf("dec_out" to predicted, "h_out" to hOut, "c_out" to cOut), "predict")
        now = 1 - now
      }

      override fun joint(encoderFrames: FloatArray, frameIndex: Int): FloatArray {
        frameIn.writeFloat(encoderFrames.copyOfRange(frameIndex * frameSize, (frameIndex + 1) * frameSize))
        decoder.run(jointIn, jointOut, "joint")
        return jointOut.getValue("logits").readFloat()
      }

      fun close() = (listOf(tokenIn, predicted, frameIn) + jointOut.values + states.flatten()).forEach { it.close() }
    }

  private val plan = StreamingChunkPlan()
  private val greedy = RnntGreedyDecoder(networks, BLANK)
  private var chunker = StreamingChunker(plan)

  init {
    reset()
  }

  /** Starts a new recording, in English. */
  fun reset() {
    languageIn.writeFloat(FloatArray(LANGUAGES).also { it[ENGLISH] = 1f })
    caches[0].forEachIndexed { i, buffer -> buffer.writeFloat(FloatArray(cacheSizes[i])) }
    greedy.start()
    chunker = StreamingChunker(plan)
  }

  /** Takes the next samples (16 kHz) and gives the tokens they completed, each with its 80 ms frame. */
  fun push(samples: FloatArray): List<EmittedToken> = chunker.push(samples).flatMap { chunk(it) }

  fun finish(): List<EmittedToken> = chunker.finish().flatMap { chunk(it) }

  private fun chunk(chunk: StreamingChunker.Chunk): List<EmittedToken> {
    val k = chunk.index
    val written = preCaches[k % 2]
    val preOuts = PRE_OUT.zip(written).toMap() + ("embeds" to preOut)
    if (k == 0) {
      melFirstIn.getValue("pcm").writeFloat(chunk.samples)
      mel.run(melFirstIn, melFirstOut, "mel_first")
      preFirstIn.writeFloat(melFirstOut.getValue("mel").readFloat())
      pre.run(mapOf("mel" to preFirstIn), preOuts, "pre_first")
    } else {
      melIn.getValue("pcm").writeFloat(chunk.samples)
      mel.run(melIn, melOut, "mel")
      preIn.writeFloat(melOut.getValue("mel").readFloat())
      pre.run(mapOf("mel" to preIn) + PRE_IN.zip(preCaches[1 - k % 2]), preOuts, "pre")
    }
    conformerIn.writeFloat(preOut.readFloat())
    maskIn.writeFloat(plan.negMask(k))
    val inputs = HashMap<String, TensorBuffer>(mapOf("x" to conformerIn, "neg_mask" to maskIn, "one_hot" to languageIn))
    val outputs = HashMap<String, TensorBuffer>(mapOf("enc_proj" to conformerOut))
    CACHE_IN.forEachIndexed { i, name -> inputs[name] = caches[k % 2][i] }
    CACHE_OUT.forEachIndexed { i, name -> outputs[name] = caches[1 - k % 2][i] }
    conformer.run(inputs, outputs, "conformer")
    return greedy.decodeChunk(conformerOut.readFloat(), plan.framesPerChunk, k * plan.framesPerChunk)
  }

  override fun close() {
    networks.close()
    val single = listOf(preFirstIn, preIn, preOut, conformerIn, maskIn, languageIn, conformerOut)
    (single + listOf(melFirstIn, melFirstOut, melIn, melOut).flatMap { it.values } + preCaches.flatten() + caches.flatten()).forEach { it.close() }
    listOf(mel, pre, conformer, decoder).forEach { it.close() }
    env.close()
  }

  private val TensorType.numElements: Int
    get() = layout!!.dimensions.fold(1) { product, d -> product * d }

  /** Whether this processor computes in float16, which halves the work. */
  private val halfFloats: Boolean
    get() = runCatching { "asimdhp" in File("/proc/cpuinfo").readText() }.getOrDefault(true)

  private fun load(folder: File, name: String, flags: Int? = null) =
    CompiledModel.create(
      File(folder, name).path,
      CompiledModel.Options(Accelerator.CPU).apply { cpuOptions = CompiledModel.CpuOptions(THREADS, flags, null) },
      env,
    )

  companion object {
    const val MEL = "nemotron_asr_mel.tflite"
    const val PRE = "nemotron_asr_pre.tflite"
    const val CONFORMER = "nemotron_asr_conformer_f16_cpu.tflite"
    const val DECODER = "nemotron_asr_decoder_i8.tflite"
    const val SECONDS_PER_FRAME = 0.08f

    private const val THREADS = 4

    /** XNNPACK's default flags with float16 arithmetic forced; without it the float16 weights are computed in float32. */
    private const val FP16 = 7
    private const val BLANK = 13087
    private const val LANGUAGES = 128
    private const val ENGLISH = 0 // "en-US" in the model's processor_config.json
    private val PRE_IN = listOf("cache0", "cache1", "cache2")
    private val PRE_OUT = PRE_IN.map { it + "_out" }
    private val CACHE_IN = listOf("k_cache", "v_cache", "conv_cache")
    private val CACHE_OUT = listOf("k_out", "v_out", "conv_out")
  }
}
