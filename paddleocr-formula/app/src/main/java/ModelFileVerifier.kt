package io.github.johnrocky.litert.formulareader

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import java.util.Properties

internal data class VerifiedModelFile(
  val path: String,
  val size: Long,
  val lastModified: Long,
  val sha256: String,
)

internal object ModelFileVerifier {
  // The caller serializes verification with reads. The record lives beside the app-private model.
  fun verify(file: File, expectedSize: Long, expectedSha256: String): VerifiedModelFile {
    val recordFile = File(file.absolutePath + ".verified.properties")
    val exists = file.isFile
    val current =
      VerifiedModelFile(file.absolutePath, file.length(), file.lastModified(), expectedSha256)
    val properties =
      Properties().apply {
        setProperty("path", current.path)
        setProperty("size", current.size.toString())
        setProperty("lastModified", current.lastModified.toString())
        setProperty("sha256", current.sha256)
      }
    if (exists && current.size == expectedSize && readRecord(recordFile) == properties)
      return current

    Files.deleteIfExists(recordFile.toPath())
    check(exists) { "Install ${file.name} as described in the sample README." }
    check(current.size == expectedSize) {
      "${file.name} has the wrong size. Copy the pinned file again."
    }
    check(
      sha256(file) == expectedSha256 &&
        file.isFile &&
        file.length() == current.size &&
        file.lastModified() == current.lastModified
    ) {
      "${file.name} failed the SHA-256 check. Copy the pinned file again."
    }

    val target = recordFile.toPath()
    val temporary = Files.createTempFile(target.parent, "verify-", ".tmp")
    try {
      Files.newOutputStream(temporary).use { properties.store(it, null) }
      Files.move(temporary, target, ATOMIC_MOVE)
    } finally {
      Files.deleteIfExists(temporary)
    }
    return current
  }

  private fun readRecord(file: File): Properties? =
    try {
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
      var count = input.read(buffer)
      while (count != -1) {
        digest.update(buffer, 0, count)
        count = input.read(buffer)
      }
    }
    return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
  }
}
