// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import org.json.JSONArray
import java.io.Closeable
import java.io.File

/**
 * One detector and recognizers with a single input/output each. All access is serialized by
 * the activity's worker. Accelerator can be changed when experimenting with native GPU support.
 */
class Engine private constructor(
    private val dir: File,
    private val accelerator: Accelerator,
    private val env: Environment,
    private val chars: List<String>,
) : Closeable, Runners {
    private val graphs = mutableMapOf<String, Graph>()

    private class Graph(private val model: CompiledModel) : Closeable {
        private var inputs: List<TensorBuffer> = emptyList()
        private var outputs: List<TensorBuffer> = emptyList()

        init {
            try {
                inputs = model.createInputBuffers()
                outputs = model.createOutputBuffers()
                require(inputs.size == 1 && outputs.size == 1) { "Expected a single-input, single-output OCR model" }
            } catch (e: Throwable) {
                close()
                throw e
            }
        }

        fun run(input: FloatArray): FloatArray {
            inputs.single().writeFloat(input)
            model.run(inputs, outputs)
            return outputs.single().readFloat()
        }

        override fun close() {
            inputs.forEach { runCatching { it.close() } }
            outputs.forEach { runCatching { it.close() } }
            runCatching { model.close() }
        }
    }

    private fun graph(role: String, inputSize: Int): Graph = graphs.getOrPut(role) {
        val file = File(dir, MODEL_FILES.getValue(role).file)
        try {
            val model = CompiledModel.create(file.absolutePath, CompiledModel.Options(accelerator), env)
            val graph = Graph(model)
            try {
                graph.run(FloatArray(inputSize)) // Warm the model as in engine.ts.
                graph
            } catch (e: Throwable) {
                graph.close()
                throw e
            }
        } catch (e: Exception) {
            throw IllegalStateException("LiteRT could not load ${file.name}: ${e.message}", e)
        }
    }

    override fun det(nchw: FloatArray): FloatArray = graph("det", 3 * DET_SIZE * DET_SIZE).run(nchw)

    override fun rec(width: Int, nchw: FloatArray): FloatArray =
        graph("rec$width", 3 * REC_H * width).run(nchw)

    fun read(src: Raster): Page = readPage(src, this, chars)

    override fun close() {
        graphs.values.forEach { it.close() }
        graphs.clear()
        runCatching { env.close() }
    }

    companion object {
        fun create(dir: File, accelerator: Accelerator = Accelerator.CPU): Engine {
            verifyModels(dir)
            val json = JSONArray(File(dir, MODEL_FILES.getValue("characters").file).readText(Charsets.UTF_8))
            require(json.length() == VOCAB_SIZE) { "characters.json must have $VOCAB_SIZE entries" }
            val chars = List(json.length()) { json.getString(it) }
            val env = Environment.create()
            val engine = Engine(dir, accelerator, env, chars)
            try {
                engine.graph("rec320", 3 * REC_H * 320)
                engine.graph("det", 3 * DET_SIZE * DET_SIZE)
                return engine
            } catch (e: Throwable) {
                engine.close()
                throw e
            }
        }
    }
}
