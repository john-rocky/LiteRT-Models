package io.github.johnrocky.whosaidwhat.people

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.File

/** The two graphs of litert-community/Nemotron-3-Diarization-LiteRT on the phone's CPU. */
class PeopleModel(folder: File) : PeopleGraphs {
  private class Graph(file: File, inputs: List<String>, output: String, threads: Int) : AutoCloseable {
    private val options = CompiledModel.Options(Accelerator.CPU).apply { cpuOptions = CompiledModel.CpuOptions(threads, null, null) }
    private val model = CompiledModel.create(file.path, options)
    private val ins = inputs.associateWith { model.createInputBuffer(it) }
    private val outs = mapOf(output to model.createOutputBuffer(output))

    fun run(vararg values: FloatArray): FloatArray {
      ins.values.forEachIndexed { i, buffer -> buffer.writeFloat(values[i]) }
      model.run(ins, outs)
      return outs.values.first().readFloat()
    }

    override fun close() {
      (ins.values + outs.values).forEach { it.close() }
      model.close()
    }
  }

  private val front = Graph(File(folder, FRONT), listOf("mel"), "chunk_embeds", 2)
  private val encoder = Graph(File(folder, ENCODER), listOf("packed_embeds", "attn_bias", "rope_cos", "rope_sin"), "logits", 4)

  override fun frontend(mel: FloatArray) = front.run(mel)

  override fun encoder(rows: FloatArray, bias: FloatArray, cos: FloatArray, sin: FloatArray) = encoder.run(rows, bias, cos, sin)

  override fun close() {
    front.close()
    encoder.close()
  }

  companion object {
    const val FRONT = "nemotron3_diar_frontend.tflite"
    const val ENCODER = "nemotron3_diar_encoder_offline_fp16.tflite"
  }
}
