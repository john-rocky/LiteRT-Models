package io.github.johnrocky.localjson

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import java.util.Properties

internal class ModelCheckFailure : Exception()

internal object ModelFileVerifier {
    // ModelStore serializes checks. The record lives beside the app-private model.
    fun verify(file: File, expectedSize: Long, expectedSha256: String) {
        val record = File(file.absolutePath + ".verified.properties")
        val size = file.length()
        val modified = file.lastModified()
        val properties = Properties().apply {
            setProperty("path", file.absolutePath)
            setProperty("size", size.toString())
            setProperty("lastModified", modified.toString())
            setProperty("sha256", expectedSha256)
        }
        if (file.isFile && size == expectedSize && readRecord(record) == properties) return

        Files.deleteIfExists(record.toPath())
        if (!file.isFile || size != expectedSize) throw ModelCheckFailure()
        if (sha256(file) != expectedSha256 ||
            !file.isFile || file.length() != size || file.lastModified() != modified
        ) {
            throw ModelCheckFailure()
        }

        val target = record.toPath()
        val temporary = Files.createTempFile(target.parent, "verify-", ".tmp")
        try {
            Files.newOutputStream(temporary).use { properties.store(it, null) }
            Files.move(temporary, target, ATOMIC_MOVE)
        } finally {
            Files.deleteIfExists(temporary)
        }
    }

    private fun readRecord(file: File): Properties? = try {
        Properties().apply { file.inputStream().use { load(it) } }
    } catch (_: IOException) {
        null
    } catch (_: IllegalArgumentException) {
        null
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count == -1) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
