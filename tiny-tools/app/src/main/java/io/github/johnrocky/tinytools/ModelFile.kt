package io.github.johnrocky.tinytools

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.CancellationException

internal class ModelFile(context: Context) {
    class Problem(message: String) : IOException(message)

    private val dir = context.filesDir
    val file = File(dir, NAME)
    private val part = File(dir, "$NAME.part")
    val present get() = file.isFile && file.length() == SIZE

    fun download(cancelled: () -> Boolean, progress: (Long) -> Unit) {
        fun checkStop() { if (cancelled()) throw CancellationException() }
        fun space(bytes: Long) {
            if (bytes > 0 && dir.usableSpace < bytes) throw Problem("There is not enough free space for the model.")
        }
        checkStop()
        if (file.isFile && file.length() != SIZE && !file.delete()) throw Problem("The old model file could not be cleared.")
        if (part.length() > SIZE && !part.delete()) throw Problem("The unfinished download could not be cleared.")
        val offset = part.length()
        space(SIZE - offset)
        progress(offset)
        if (offset < SIZE) {
            val http = URL("https://huggingface.co/litert-community/Qwen3.5-4B/resolve/$REVISION/$NAME")
                .openConnection() as HttpURLConnection
            try {
                http.connectTimeout = 10_000
                http.readTimeout = 10_000
                http.setRequestProperty("Accept-Encoding", "identity")
                if (offset > 0) http.setRequestProperty("Range", "bytes=$offset-")
                val start = when (http.responseCode) {
                    200 -> 0L
                    206 -> {
                        val range = http.getHeaderField("Content-Range").orEmpty()
                        val end = range.takeIf { it.startsWith("bytes $offset-") && it.endsWith("/$SIZE") }
                            ?.substringAfter('-')?.substringBefore('/')?.toLongOrNull()
                        if (end == null || end !in offset until SIZE) throw Problem("The server sent the wrong part of the model.")
                        offset
                    }
                    else -> throw Problem("The model server could not send the file.")
                }
                checkStop()
                space(SIZE - part.length())
                http.inputStream.use { input ->
                    FileOutputStream(part, start > 0).buffered().use { out ->
                        val buffer = ByteArray(256 * 1024)
                        var bytes = start
                        var shown = -1L
                        progress(bytes)
                        while (true) {
                            checkStop()
                            val n = input.read(buffer)
                            if (n < 0) break
                            if (bytes + n > SIZE) throw Problem("The server sent a model of the wrong size.")
                            out.write(buffer, 0, n)
                            bytes += n
                            val percent = bytes * 100 / SIZE
                            if (percent != shown) {
                                shown = percent
                                progress(bytes)
                            }
                        }
                    }
                }
            } finally {
                http.disconnect()
            }
        }
        checkStop()
        if (part.length() != SIZE) throw Problem("The model download ended early.")
        progress(SIZE)
        if (!matchesChecksum(part, cancelled)) {
            if (!part.delete()) throw Problem("The model checksum did not match and the file could not be cleared.")
            throw Problem("The model checksum did not match, so the download was cleared.")
        }
        if (!part.renameTo(file)) throw Problem("The model file could not be saved.")
    }

    fun matchesChecksum(file: File = this.file, cancelled: () -> Boolean = { false }): Boolean {
        val sha = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(256 * 1024)
            while (true) {
                if (cancelled()) throw CancellationException()
                val n = input.read(buffer)
                if (n < 0) break
                sha.update(buffer, 0, n)
            }
        }
        if (cancelled()) throw CancellationException()
        return sha.digest().joinToString("") { "%02x".format(it) } == SHA
    }

    companion object {
        const val SIZE = 2_399_256_576L
        private const val NAME = "Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm"
        private const val REVISION = "598393e9548d831df216fe6b528be305769f1119"
        private const val SHA = "f691016e145a00610a0b640e2402c0cce7286aa5a46dacc47c260108e80a9845"
    }
}
