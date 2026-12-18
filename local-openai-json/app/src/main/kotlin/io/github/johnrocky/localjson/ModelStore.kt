package io.github.johnrocky.localjson

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.ConnectException
import java.net.HttpURLConnection
import java.net.NoRouteToHostException
import java.net.SocketTimeoutException
import java.net.URL
import java.net.UnknownHostException
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

internal sealed interface ModelPreparation {
    data object Pending : ModelPreparation
    data class Downloading(val bytes: Long) : ModelPreparation {
        val percent get() = (100 * bytes / ModelStore.SIZE).toInt()
    }
    data object Checking : ModelPreparation
    data object Ready : ModelPreparation
    data class Failed(val message: String) : ModelPreparation
}

internal object ModelStore {
    const val NAME = "LFM3-Omni-2B_int8.litertlm"
    const val SIZE = 3_226_812_416L
    private const val SHA256 = "2bb3ecc360523afc420895f1d5fd1b490dbe93608add532bae9e004b880f6c56"
    private const val MODEL_REVISION = "ea75754fc2ccbd9573b66ff64b16c3774c53bbaa"
    private const val MODEL_URL =
        "https://huggingface.co/litert-community/LFM3-Omni-2B-LiteRT/resolve/$MODEL_REVISION/$NAME"
    private val contentRange = Regex("""bytes (\d+)-(\d+)/(\d+)""")

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val state = MutableStateFlow<ModelPreparation>(ModelPreparation.Pending)
    val preparation = state.asStateFlow()
    val isReady get() = state.value == ModelPreparation.Ready

    // The app's own external files folder: `adb push` can write there without run-as, and it is removed on uninstall.
    fun location(context: Context): File = (context.getExternalFilesDir(null) ?: context.filesDir).resolve(NAME)

    @Synchronized
    fun prepare(context: Context, retry: Boolean = false) {
        val current = state.value
        if (current != ModelPreparation.Pending && !(retry && current is ModelPreparation.Failed)) return
        val app = context.applicationContext
        state.value = ModelPreparation.Checking
        scope.launch {
            try {
                obtain(location(app), retry)
                state.value = ModelPreparation.Ready
            } catch (_: ModelCheckFailure) {
                state.value = ModelPreparation.Failed("Model check failed (size or checksum). Copy it again or tap Retry.")
            } catch (failure: Exception) {
                val reason = when (failure) {
                    is DownloadFailure -> failure.message
                    is UnknownHostException, is NoRouteToHostException, is ConnectException -> "No network connection"
                    is SocketTimeoutException -> "Connection timed out"
                    else -> "Could not read or save the model"
                }
                state.value = ModelPreparation.Failed("Download failed: $reason")
            }
        }
    }

    private fun obtain(target: File, retry: Boolean) {
        if (target.exists()) {
            try {
                ModelFileVerifier.verify(target, SIZE, SHA256)
                // A download that was stopped before a USB copy leaves its partial file behind.
                Files.deleteIfExists(File(target.parentFile, "$NAME.part").toPath())
                return
            } catch (failure: ModelCheckFailure) {
                // A replacement copied over USB is checked before discarding the bad file.
                if (!retry) throw failure
                Files.delete(target.toPath())
            }
        }

        val part = File(target.parentFile, "$NAME.part")
        if (part.length() > SIZE) Files.delete(part.toPath())
        while (part.length() < SIZE) fetch(part)
        Files.move(part.toPath(), target.toPath(), ATOMIC_MOVE)
        state.value = ModelPreparation.Checking
        try {
            ModelFileVerifier.verify(target, SIZE, SHA256)
        } catch (failure: ModelCheckFailure) {
            Files.deleteIfExists(target.toPath())
            throw failure
        }
    }

    private fun fetch(part: File) {
        val offset = part.length()
        state.value = ModelPreparation.Downloading(offset)
        val connection = URL(MODEL_URL).openConnection() as HttpURLConnection
        try {
            connection.connectTimeout = 20_000
            connection.readTimeout = 60_000
            connection.setRequestProperty("Accept-Encoding", "identity")
            if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
            val status = connection.responseCode
            val end = when (status) {
                HttpURLConnection.HTTP_OK -> SIZE
                HttpURLConnection.HTTP_PARTIAL -> rangeEnd(connection, offset)
                else -> throw DownloadFailure("HTTP $status")
            }
            val append = status == HttpURLConnection.HTTP_PARTIAL
            var received = if (append) offset else 0L
            var progress = ModelPreparation.Downloading(received)
            state.value = progress
            try {
                connection.inputStream.buffered().use { input ->
                    FileOutputStream(part, append).buffered().use { out ->
                        val buffer = ByteArray(128 * 1024)
                        while (true) {
                            val count = input.read(buffer)
                            if (count == -1) break
                            received += count
                            if (received > end) throw DownloadFailure("Unexpected download size")
                            out.write(buffer, 0, count)
                            val next = ModelPreparation.Downloading(received)
                            if (next.percent != progress.percent) {
                                progress = next
                                state.value = progress
                            }
                        }
                    }
                }
            } finally {
                state.value = ModelPreparation.Downloading(part.length())
            }
            if (received != end) throw DownloadFailure("Download interrupted")
        } finally {
            connection.disconnect()
        }
    }

    private fun rangeEnd(connection: HttpURLConnection, offset: Long): Long {
        val range = contentRange.matchEntire(connection.getHeaderField("Content-Range").orEmpty())
            ?: throw DownloadFailure("Invalid download range")
        val (first, last, total) = range.destructured
        val end = last.toLongOrNull()
        if (first.toLongOrNull() != offset || total.toLongOrNull() != SIZE ||
            end == null || end !in offset until SIZE
        ) {
            throw DownloadFailure("Invalid download range")
        }
        return end + 1
    }

    private class DownloadFailure(override val message: String) : IOException(message)
}
