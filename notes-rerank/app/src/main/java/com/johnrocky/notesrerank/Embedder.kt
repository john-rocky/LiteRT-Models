package com.johnrocky.notesrerank

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.Closeable
import java.io.File

/** All buffers and graphs belong to the activity's single inference worker. */
class AndroidGraphs(context: Context, files: Map<String, File>) : GraphRunner, Closeable {
  private val environment = Environment.create(context)
  private val models = mutableMapOf<Graph, CompiledModel>()

  init {
    try {
      for (graph in Graph.entries) {
        val options =
          CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
          }
        models[graph] =
          CompiledModel.create(files.getValue(graph.path).absolutePath, options, environment)
      }
    } catch (e: Throwable) {
      close()
      throw e
    }
  }

  override fun run(graph: Graph, ids: IntArray, mask: FloatArray): FloatArray {
    val model = models.getValue(graph)
    val signature = graph.signature
    model.createInputBuffer("input_ids", signature).use { tokens ->
      model.createInputBuffer("attention_mask", signature).use { attention ->
        model.createOutputBuffer(graph.output, signature).use { output ->
          tokens.writeInt(ids)
          attention.writeFloat(mask)
          model.run(
            mapOf("input_ids" to tokens, "attention_mask" to attention),
            mapOf(graph.output to output),
            signature,
          )
          return output.readFloat()
        }
      }
    }
  }

  override fun close() {
    models.values.forEach { it.close() }
    environment.close()
  }
}
