package com.johnrocky.documentsearch

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.Closeable
import java.io.File
import java.security.MessageDigest

private const val SIGNATURE = "serving_default"
private fun graph(window: Int) = "hs_embed_1_L${window}_fp16_int8emb.tflite"

class ModelFiles(val directory: File) {
    private val expected = mapOf(
        "tokenizer.json" to (34363286L to "f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a"),
        graph(64) to (128340864L to "ce2cd4bd33d6587ebbfdb6f3cfd164f354268ed24cc9a78988d02c1a4b015088"),
        graph(128) to (128554512L to "4f9118d8fe9305f886dc446ef95a3bdfc8df3af3d9a942951d916c4fef3be0ff")
    )
    fun unavailable(): List<String> = expected.mapNotNull { (name, metadata) ->
        val file = File(directory, name)
        when {
            !file.isFile -> "$name (missing)"
            !file.canRead() -> "$name (unreadable)"
            file.length() != metadata.first -> "$name (incomplete)"
            else -> null
        }
    }
    fun verified(name: String): File {
        val file = File(directory, name)
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(65536)
            while (true) {
                val size = input.read(buffer)
                if (size < 0) break
                digest.update(buffer, 0, size)
            }
        }
        require(digest.digest().joinToString("") { "%02x".format(it) } == expected.getValue(name).second) {
            "Replace $name with the published file."
        }
        return file
    }
}

interface TextEncoder : Closeable {
    val tokenizer: SearchTokenizer
    fun embed(ids: IntArray): FloatArray
}

class Embedder(context: Context, private val files: ModelFiles) : TextEncoder {
    override val tokenizer = SearchTokenizer(files.verified("tokenizer.json"))
    private val environment = Environment.create(context)
    private val models = mutableMapOf<Int, CompiledModel>()
    override fun embed(ids: IntArray): FloatArray {
        val window = windowFor(ids.size)
        val model = models.getOrPut(window) {
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
            }
            CompiledModel.create(files.verified(graph(window)).absolutePath, options, environment)
        }
        model.createInputBuffer("input_ids", SIGNATURE).use { tokens ->
            model.createInputBuffer("attention_mask", SIGNATURE).use { mask ->
                model.createOutputBuffer("embedding", SIGNATURE).use { output ->
                    tokens.writeInt(ids.copyOf(window))
                    mask.writeFloat(FloatArray(window) { if (it < ids.size) 1f else 0f })
                    model.run(mapOf("input_ids" to tokens, "attention_mask" to mask),
                        mapOf("embedding" to output), SIGNATURE)
                    return output.readFloat().also { v ->
                        check(v.size == 384 && v.all { it.isFinite() } && v.any { it != 0f }) { "Invalid embedding" }
                    }
                }
            }
        }
    }
    override fun close() {
        models.values.forEach { it.close() }
        environment.close()
    }
}
