package com.johnrocky.photosearch

import android.content.Context
import com.google.ai.edge.litert.*
import java.io.File
import java.io.InputStream
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

fun sha256(input: InputStream): String {
    val hash = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(128 * 1024)
    while (true) {
        val n = input.read(buffer)
        if (n < 0) break
        hash.update(buffer, 0, n)
    }
    return hash.digest().joinToString("") { "%02x".format(it) }
}

class ModelFiles(context: Context) {
    val directory = File(context.filesDir, "models").also { it.mkdirs() }
    private val manifest =
        context.assets.open("models.tsv").bufferedReader().useLines { lines ->
            lines.drop(1).map { it.split('\t') }.toList()
        }

    fun prepare(download: Boolean, progress: (String) -> Unit) {
        for ((name, url, bytes, sha) in manifest) {
            val dest = File(directory, name)
            fun valid(file: File) =
                file.length() == bytes.toLong() && file.inputStream().use(::sha256) == sha
            progress("Checking $name")
            if (valid(dest)) continue
            require(download) { "Download models to start indexing." }
            val tmp = File(directory, "$name.part")
            try {
                val conn =
                    URL(url).openConnection().apply {
                        connectTimeout = 30000
                        readTimeout = 120000
                    }
                conn.getInputStream().buffered().use { input ->
                    tmp.outputStream().buffered().use { out ->
                        val buffer = ByteArray(256 * 1024)
                        var count = 0L
                        var percent = -1
                        while (true) {
                            val n = input.read(buffer)
                            if (n < 0) break
                            out.write(buffer, 0, n)
                            count += n
                            require(count <= bytes.toLong()) { "$name exceeds its pinned size." }
                            val next = (count * 100 / bytes.toLong()).toInt()
                            if (percent != next) progress("Downloading $name · $next%")
                            percent = next
                        }
                    }
                }
                require(valid(tmp)) { "SHA-256 check failed for $name." }
                Files.move(
                    tmp.toPath(),
                    dest.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } finally {
                tmp.delete()
            }
        }
    }
}

class Graphs(context: Context, private val directory: File) : AutoCloseable {
    val tokenizer = PhotoTokenizer(File(directory, "tokenizer.json"))
    private val env = Environment.create(context)
    private val options =
        CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
        }
    private var loaded: CompiledModel? = null
    private var loadedFile = ""

    // All callers share one worker. Release the previous tower before mapping the next one.
    private fun graph(filename: String): CompiledModel {
        if (filename == loadedFile)
            loaded?.let {
                return it
            }
        loaded?.close()
        loaded = null
        return CompiledModel.create(File(directory, filename).path, options, env).also {
            loaded = it
            loadedFile = filename
        }
    }

    private fun run(
        model: CompiledModel,
        signature: String,
        inputs: Map<String, Any>,
        outputs: List<String>,
    ): FloatArray {
        val ib = mutableMapOf<String, TensorBuffer>()
        val ob = mutableMapOf<String, TensorBuffer>()
        try {
            for ((key, value) in inputs) {
                val buf = model.createInputBuffer(key, signature)
                ib[key] = buf
                when (value) {
                    is FloatArray -> buf.writeFloat(value)
                    is IntArray -> buf.writeInt(value)
                    else -> error("Unknown tensor type")
                }
            }
            for (name in outputs) ob[name] = model.createOutputBuffer(name, signature)
            model.run(ib, ob, signature)
            return ob.getValue(outputs.first()).readFloat()
        } finally {
            ob.values.forEach { it.close() }
            ib.values.forEach { it.close() }
        }
    }

    fun vision(frame: Frame): FloatArray {
        val graph = graph("vision-fp16.tflite")
        val merged =
            run(
                graph,
                "vision_rows",
                mapOf("pixels" to frame.pixels, "patch_valid" to frame.patch),
                listOf("merged", "patch_conv"),
            )
        return run(
            graph,
            "vision_pool",
            mapOf("rows" to frame.poolInput(merged), "row_valid" to frame.rowMask),
            listOf("embedding", "vision_norm", "vision_projection", "vision_projection_input"),
        )
    }

    fun prepareText() {
        graph("text-fp16.tflite")
    }

    fun text(caption: Caption) =
        run(
            graph("text-fp16.tflite"),
            "text",
            mapOf("input_ids" to caption.tokens, "attention_mask" to caption.mask),
            listOf("embedding", "text_norm", "text_projection", "text_projection_input"),
        )

    override fun close() {
        loaded?.close()
        loaded = null
        env.close()
    }
}
