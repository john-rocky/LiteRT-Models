package com.johnrocky.notesrerank

import java.io.File
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

data class Asset(val path: String, val bytes: Long, val sha256: String, val url: String)

class ModelFiles(private val directory: File, manifest: InputStream) {
  val assets =
    manifest.bufferedReader().useLines { lines ->
      lines
        .drop(1)
        .map {
          val (path, bytes, hash, url) = it.split('\t')
          Asset(path, bytes.toLong(), hash, url)
        }
        .toList()
    }

  private fun valid(file: File, asset: Asset): Boolean {
    if (!file.isFile || file.length() != asset.bytes) return false
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().buffered().use { input ->
      val buffer = ByteArray(128 * 1024)
      while (true) {
        val count = input.read(buffer)
        if (count < 0) break
        digest.update(buffer, 0, count)
      }
    }
    return digest.digest().joinToString("") { "%02x".format(it) } == asset.sha256
  }

  fun verify(): Map<String, File> =
    assets.associate { asset ->
      val file = File(directory, asset.path)
      require(valid(file, asset)) { "Download models to install or repair the search files." }
      asset.path to file
    }

  fun download(progress: (Int) -> Unit) {
    var completed = 0L
    val total = assets.sumOf { it.bytes }
    var last = -1
    fun report(bytes: Long) {
      val percent = ((completed + bytes) * 100 / total).toInt()
      if (percent != last) {
        last = percent
        progress(percent)
      }
    }
    for (asset in assets) {
      val target = File(directory, asset.path)
      if (!valid(target, asset)) {
        target.parentFile!!.mkdirs()
        val part = File.createTempFile("model-", ".part", target.parentFile)
        val connection = URL(asset.url).openConnection() as HttpURLConnection
        try {
          connection.connectTimeout = 20_000
          connection.readTimeout = 60_000
          connection.inputStream.use { input ->
            part.outputStream().use { output ->
              val buffer = ByteArray(128 * 1024)
              var written = 0L
              while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                written += count
                require(written <= asset.bytes) { "Unexpected download size for ${asset.path}." }
                output.write(buffer, 0, count)
                report(written)
              }
            }
          }
          require(valid(part, asset)) { "Download check failed for ${asset.path}. Try again." }
          Files.move(
            part.toPath(),
            target.toPath(),
            StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING,
          )
        } finally {
          connection.disconnect()
          part.delete()
        }
      }
      completed += asset.bytes
      report(0)
    }
  }
}
