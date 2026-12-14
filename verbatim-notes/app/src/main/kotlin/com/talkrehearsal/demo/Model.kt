package com.talkrehearsal.demo

import java.io.File
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import javax.net.ssl.HttpsURLConnection

internal object Model {
    // Picked at build time with -PtranscribeModel=nano (default: full); see app/build.gradle.kts.
    const val NAME = BuildConfig.MODEL_NAME
    const val LABEL = BuildConfig.MODEL_LABEL
    private const val SIZE = BuildConfig.MODEL_SIZE
    private const val HASH = BuildConfig.MODEL_SHA256
    private const val URL_BASE = BuildConfig.MODEL_URL_BASE
    private var checked: File? = null

    // Called only on the shared worker. A new process also verifies adb-staged files.
    fun obtain(dir: File, progress: (String) -> Unit): File {
        val model = File(dir, NAME)
        if (model == checked && model.length() == SIZE) return model
        fun digest() = MessageDigest.getInstance("SHA-256")
        fun valid(hash: MessageDigest) = hash.digest().joinToString("") { "%02x".format(it) } == HASH
        val buffer = ByteArray(256 * 1024)
        if (model.length() == SIZE) {
            progress("Checking model…")
            val hash = digest()
            model.inputStream().buffered().use { input ->
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    hash.update(buffer, 0, n)
                }
            }
            if (valid(hash)) { checked = model; return model }
        }
        val temp = File(dir, "$NAME.part")
        val connection = URL(URL_BASE + NAME).openConnection() as HttpsURLConnection
        connection.connectTimeout = 30000
        connection.readTimeout = 60000
        try {
            val hash = digest()
            var total = 0L
            var percent = -1
            connection.inputStream.use { input ->
                temp.outputStream().use { out ->
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        total += n
                        check(total <= SIZE) { "Downloaded model exceeds the expected size" }
                        hash.update(buffer, 0, n)
                        out.write(buffer, 0, n)
                        val newPercent = (100 * total / SIZE).toInt()
                        if (newPercent != percent) {
                            progress("Downloading model · $newPercent%")
                            percent = newPercent
                        }
                    }
                    out.fd.sync()
                }
            }
            check(total == SIZE && valid(hash)) { "Model failed its SHA-256 check" }
            Files.move(temp.toPath(), model.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            checked = model
            return model
        } finally {
            connection.disconnect()
            temp.delete()
        }
    }
}

internal object NativeEngine {
    init { System.loadLibrary("talk_rehearsal") }
    external fun load(model: String, cache: String)
    external fun transcribe(pcm16k: FloatArray): String
}
