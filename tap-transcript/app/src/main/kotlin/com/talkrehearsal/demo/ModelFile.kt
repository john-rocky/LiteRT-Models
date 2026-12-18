/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.talkrehearsal.demo

import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import javax.net.ssl.HttpsURLConnection

internal class ModelProblem(val line: String, cause: Exception? = null) : Exception(line, cause)

/** Called serially on the activity worker. Each launch checks private files before using the network. */
internal class ModelFile(
    private val label: String,
    private val name: String,
    private val size: Long,
    private val sha256: String,
    private val url: String,
    private val repairImmediately: Boolean = false
) {
    private val invalid = "$label verification failed. Connect to download a valid copy."
    private val missing = "$label missing. Connect once to download it, then retry."

    fun obtain(dir: File, progress: (String) -> Unit, download: () -> InputStream = ::open): File {
        val file = File(dir, name)
        val partial = File(dir, "$name.part")
        partial.delete()
        if (file.isFile) {
            progress("Checking ${label.lowercase()}…")
            if (file.length() == size && file.inputStream().use { verified(it) }) return file
            // Preserve automatic speech model repair. Report a corrupt staged aligner before retrying.
            if (!repairImmediately) {
                Files.delete(file.toPath())
                throw ModelProblem(invalid)
            }
        }

        try {
            progress("Downloading ${label.lowercase()} · 0%")
            val stream = try {
                download()
            } catch (e: java.io.IOException) {
                throw ModelProblem(if (file.exists()) invalid else missing, e)
            }
            stream.use { input ->
                partial.outputStream().use { output ->
                    if (!verified(input, output, progress)) throw ModelProblem(invalid)
                    output.fd.sync()
                }
            }
            Files.move(partial.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING)
            return file
        } catch (e: java.io.IOException) {
            throw ModelProblem("$label download interrupted. Check storage and connection, then retry.", e)
        } finally {
            partial.delete()
        }
    }

    private fun open(): InputStream {
        val connection = URL(url).openConnection() as HttpsURLConnection
        connection.connectTimeout = 30000
        connection.readTimeout = 60000
        try {
            if (connection.responseCode != 200) throw java.io.IOException("HTTP ${connection.responseCode}")
            return connection.inputStream
        } catch (e: Exception) {
            connection.disconnect()
            throw e
        }
    }

    private fun verified(input: InputStream, output: OutputStream? = null, progress: (String) -> Unit = {}): Boolean {
        val hash = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(256 * 1024)
        var total = 0L
        var percent = 0
        while (true) {
            val n = input.read(buffer)
            if (n < 0) break
            total += n
            if (total > size) return false
            hash.update(buffer, 0, n)
            output?.write(buffer, 0, n)
            val current = (100 * total / size).toInt()
            if (output != null && current != percent) {
                progress("Downloading ${label.lowercase()} · $current%")
                percent = current
            }
        }
        return total == size && hash.digest().joinToString("") { "%02x".format(it) } == sha256
    }
}
