package com.johnrocky.askphoto

import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.security.MessageDigest
import kotlin.coroutines.coroutineContext

internal const val MODEL_NAME = "VisionPsy2-850M-VL_int8.litertlm"
internal const val MODEL_BYTES = 1_303_966_384L
internal const val MODEL_SHA256 = "33e8b9062f6fb16e065d9e7b9692511d13347198621c06afcdb19689eb3e1b05"
private const val MODEL_URL =
    "https://huggingface.co/mlboydaisuke/VisionPsy2-850M-LiteRT-LM/resolve/main/$MODEL_NAME"
private const val BUFFER_SIZE = 128 * 1024

internal class ModelIntegrityException(message: String) : IOException(message)

internal suspend fun verifyModel(
    file: File,
    expectedBytes: Long = MODEL_BYTES,
    expectedSha256: String = MODEL_SHA256,
) {
    val size = file.length()
    if (size != expectedBytes) {
        throw ModelIntegrityException("Model size is $size bytes. Expected $expectedBytes bytes.")
    }

    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(BUFFER_SIZE)
    var bytesRead = 0L
    file.inputStream().use { input ->
        while (true) {
            coroutineContext.ensureActive()
            val count = input.read(buffer)
            if (count < 0) break
            bytesRead += count
            digest.update(buffer, 0, count)
        }
    }
    if (bytesRead != expectedBytes) {
        throw ModelIntegrityException("Model size changed during verification. Please download it again.")
    }
    val actualHash = digest.digest().toHexString()
    if (actualHash != expectedSha256) {
        throw ModelIntegrityException("The model's SHA-256 does not match. Please download it again.")
    }
}

internal class ModelDownload(
    filesDir: File,
    private val expectedBytes: Long = MODEL_BYTES,
    private val expectedSha256: String = MODEL_SHA256,
    private val openConnection: () -> HttpURLConnection = {
        URI(MODEL_URL).toURL().openConnection() as HttpURLConnection
    },
) {
    val model = File(filesDir, MODEL_NAME)
    private val partial = File(filesDir, "$MODEL_NAME.part")

    suspend fun verifySaved() = access.withLock {
        verifySavedFile()
    }

    suspend fun download(onProgress: (Int) -> Unit, onVerifying: () -> Unit) = access.withLock {
        if (model.isFile) {
            onVerifying()
            try {
                verifySavedFile()
                return@withLock
            } catch (_: ModelIntegrityException) {
                // The invalid file was removed. Continue with the resumable download.
            }
        }
        if (partial.length() > expectedBytes) removePartial()
        while (partial.length() < expectedBytes) {
            transfer(partial.length(), onProgress)
        }
        coroutineContext.ensureActive()
        onVerifying()
        try {
            verifyModel(partial, expectedBytes, expectedSha256)
        } catch (error: ModelIntegrityException) {
            removePartial()
            throw error
        }
        coroutineContext.ensureActive()
        if (!partial.renameTo(model)) throw IOException("Could not save the verified model.")
    }

    private suspend fun verifySavedFile() {
        try {
            verifyModel(model, expectedBytes, expectedSha256)
        } catch (error: ModelIntegrityException) {
            if (!model.delete() && model.exists()) {
                throw IOException("Could not remove the invalid model.", error)
            }
            throw error
        }
    }

    private suspend fun transfer(offset: Long, onProgress: (Int) -> Unit) {
        val connection = openConnection()
        try {
            connection.connectTimeout = 20_000
            connection.readTimeout = 20_000
            connection.setRequestProperty("Accept-Encoding", "identity")
            if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
            val (start, end) = responseRange(connection, offset)
            var saved = start
            var progress = (saved * 100 / expectedBytes).toInt()
            onProgress(progress)
            val buffer = ByteArray(BUFFER_SIZE)
            connection.inputStream.use { input ->
                FileOutputStream(partial, start > 0).use { output ->
                    while (true) {
                        coroutineContext.ensureActive()
                        val count = input.read(buffer)
                        if (count < 0) break
                        if (saved + count > end + 1) {
                            throw ModelIntegrityException("The server sent more model data than expected.")
                        }
                        output.write(buffer, 0, count)
                        saved += count
                        val nextProgress = (saved * 100 / expectedBytes).toInt()
                        if (nextProgress != progress) {
                            progress = nextProgress
                            onProgress(progress)
                        }
                    }
                    if (saved != end + 1) {
                        throw IOException("The download was interrupted. Tap Download model to resume.")
                    }
                    output.fd.sync()
                }
            }
        } catch (error: ModelIntegrityException) {
            removePartial()
            throw error
        } finally {
            connection.disconnect()
        }
    }

    private fun responseRange(connection: HttpURLConnection, offset: Long): Pair<Long, Long> {
        val status = connection.responseCode
        val range = when (status) {
            HttpURLConnection.HTTP_OK -> 0L to expectedBytes - 1
            HttpURLConnection.HTTP_PARTIAL -> {
                val parts = CONTENT_RANGE.matchEntire(connection.getHeaderField("Content-Range").orEmpty())
                    ?.groupValues
                val start = parts?.get(1)?.toLongOrNull()
                val end = parts?.get(2)?.toLongOrNull()
                val total = parts?.get(3)?.toLongOrNull()
                if (start == null || start != offset || end == null || end < offset ||
                    end >= expectedBytes || total != expectedBytes
                ) {
                    throw ModelIntegrityException("The server returned an unexpected model byte range.")
                }
                start to end
            }
            else -> throw IOException("The model server returned HTTP $status.")
        }
        val advertisedBytes = connection.getHeaderFieldLong("Content-Length", -1)
        if (advertisedBytes >= 0 && advertisedBytes != range.second - range.first + 1) {
            throw ModelIntegrityException("The server reported an unexpected download size.")
        }
        return range
    }

    private fun removePartial() {
        if (!partial.delete() && partial.exists()) throw IOException("Could not reset the partial download.")
    }

    private companion object {
        val access = Mutex()
        val CONTENT_RANGE = Regex("bytes (\\d+)-(\\d+)/(\\d+)")
    }
}
