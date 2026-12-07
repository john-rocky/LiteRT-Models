package com.fluidspeech.demo

import android.content.Context
import android.os.Build
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Locale

internal class Models(context: Context) {
    private val manifest = JSONObject(context.assets.open("models.json").bufferedReader().use { it.readText() })
    private val revision = manifest.getString("revision")
    val directory = File(context.filesDir, "models/$revision")
    private val files = manifest.getJSONObject("files")
    val available = (if (Build.SOC_MODEL.equals("SM8850", ignoreCase = true) ||
        Build.SOC_MODEL.startsWith("SM8850-", ignoreCase = true)) listOf("npu") else emptyList()) + listOf("gpu", "cpu")

    fun prepare(backend: String, message: (String) -> Unit) {
        require(backend in available)
        directory.mkdirs()
        val buckets = if (backend == "npu") listOf("5", "7.5", "10", "15", "20", "25", "30") else listOf("10", "20", "30")
        val names = mutableListOf("tokenizer.json", "fluid_speech_pro_decoder_i8.tflite")
        for (b in buckets) {
            names += "fluid_speech_pro_mel_${b}s.tflite"
            if (backend != "npu") names += "fluid_speech_pro_encoder_${b}s_${if (backend == "gpu") "f16" else "i8"}.tflite"
        }
        if (backend == "npu") names += "fluid_speech_pro_encoder_7buckets_f16_sm8850_npu_aot.tflite"
        names.forEachIndexed { index, name ->
            val meta = files.getJSONObject(name)
            val output = File(directory, name)
            // Only verified downloads are renamed to their final names in this private revision directory.
            if (output.isFile && output.length() == meta.getLong("size")) return@forEachIndexed
            message("Downloading $backend files  ·  ${index + 1} / ${names.size}")
            val connection = URL("https://huggingface.co/litert-community/fluid-speech-pro/resolve/$revision/$name")
                .openConnection() as HttpURLConnection
            connection.connectTimeout = 30000
            connection.readTimeout = 120000
            val temp = File.createTempFile("model-", ".part", directory)
            try {
                check(connection.responseCode == 200) { "Hub returned HTTP ${connection.responseCode} for $name" }
                val md = MessageDigest.getInstance("SHA-256")
                connection.inputStream.use { input ->
                    temp.outputStream().buffered().use { sink ->
                        val block = ByteArray(262144)
                        while (true) {
                            val n = input.read(block)
                            if (n < 0) break
                            sink.write(block, 0, n)
                            md.update(block, 0, n)
                        }
                    }
                }
                val digest = md.digest().joinToString("") { "%02x".format(Locale.ROOT, it) }
                check(temp.length() == meta.getLong("size") && digest == meta.getString("sha256")) { "Checksum failed for $name" }
                check(temp.renameTo(output)) { "Unable to store $name" }
            } finally { connection.disconnect(); temp.delete() }
        }
    }
}
