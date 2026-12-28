package com.voiceisolator

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.LiteRtException
import com.google.ai.edge.litert.TensorBuffer
import com.voiceisolator.host.Host
import java.io.File
import java.net.URL
import java.net.HttpURLConnection
import java.security.MessageDigest
import java.util.concurrent.Executors

/** All engine calls, including preparation, run on worker so native buffers stay thread-confined. */
object Engine {
    val worker = Executors.newSingleThreadExecutor()
    private const val revision = "4b7c5692eaf5363712de74e842e2c79c90d8a28f"
    private const val signature = "serving_default"
    private data class Asset(val name: String, val sha: String, val size: Long)
    private val gpu = Asset("voice_isolator_8s_rank_aligned_fp32.tflite",
        "a0709b051cfec5b2d31a82356e685522070562aaee7a1921df9c8e4c12d295b0", 272868308)
    private val cpu = Asset("voice_isolator_8s_fp32.tflite",
        "295a312c0d6a1c7d08a423c36396fae47df69122b1fbc9d69bb9afd3e2bbf147", 272390120)
    private var active: Graph? = null

    private fun obtain(dir: File, asset: Asset, label: String, status: (String) -> Unit): File {
        val final = File(dir, asset.name)
        if (final.isFile && final.length() == asset.size) return final
        val temp = File(dir, asset.name + ".part")
        val connection = URL("https://huggingface.co/litert-community/voice-isolator/resolve/$revision/${asset.name}")
            .openConnection() as HttpURLConnection
        connection.connectTimeout = 30000
        connection.readTimeout = 60000
        val hash = MessageDigest.getInstance("SHA-256")
        try {
            connection.inputStream.buffered().use { input ->
                temp.outputStream().buffered().use { output ->
                    val buffer = ByteArray(128 * 1024)
                    var total = 0L
                    var percent = -1L
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        total += n
                        check(total <= asset.size)
                        output.write(buffer, 0, n)
                        hash.update(buffer, 0, n)
                        val p = total * 100 / asset.size
                        if (p != percent) { percent = p; status("Downloading $label · $p%") }
                    }
                    check(total == asset.size) { "Incomplete model download" }
                }
            }
            check(hash.digest().joinToString("") { "%02x".format(it) } == asset.sha) { "Model checksum mismatch" }
            check(temp.renameTo(final))
            return final
        } finally {
            connection.disconnect()
            temp.delete()
        }
    }

    fun prepare(context: Context, status: (String) -> Unit): Graph {
        active?.let { return it }
        val dir = File(context.filesDir, revision).apply { mkdirs() }
        val fast = obtain(dir, gpu, "GPU model", status)
        val fallback = obtain(dir, cpu, "offline CPU backup", status)
        status("Preparing the GPU…")
        val graph = try {
            // The same GPU draws the app's screen. At a low priority the model leaves it room, so the clock and the play line keep moving.
            val options = CompiledModel.Options(Accelerator.GPU).apply {
                gpuOptions = CompiledModel.GpuOptions(priority = CompiledModel.GpuOptions.Priority.LOW)
            }
            Graph(CompiledModel.create(fast.path, options, null), "GPU")
        } catch (error: LiteRtException) {
            Log.w("VoiceIsolator", "GPU preparation failed", error)
            status("GPU unavailable · preparing CPU (8 threads)…")
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = 8)
            }
            Graph(CompiledModel.create(fallback.path, options, null), "CPU")
        }
        active = graph
        return graph
    }

    class Graph(private val model: CompiledModel, val backend: String) {
        private val inputs = mutableMapOf<String, TensorBuffer>()
        private val outputs = mutableMapOf<String, TensorBuffer>()
        init {
            try {
                for (name in listOf("spectrum", "valid_frames")) inputs[name] = model.createInputBuffer(name, signature)
                outputs["decoder_raw"] = model.createOutputBuffer("decoder_raw", signature)
            } catch (e: Throwable) {
                outputs.values.forEach { it.close() }
                inputs.values.forEach { it.close() }
                model.close()
                throw e
            }
        }
        fun run(data: Host.Inputs): FloatArray {
            inputs.getValue("spectrum").writeFloat(data.spectrum)
            inputs.getValue("valid_frames").writeFloat(data.validFrames)
            model.run(inputs, outputs, signature)
            return outputs.getValue("decoder_raw").readFloat()
        }
    }
}
