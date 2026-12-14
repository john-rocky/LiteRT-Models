package io.github.johnrocky.litert.tablereader

import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE

internal object ModelStore {
  const val NAME = "granite-docling-v2-500m-VL_int8.litertlm"
  private const val SIZE = 988353440L
  private const val SHA = "124a596822b84e1ecce9c607737adac468af5974d773c582c079f32d1113e818"
  private const val URL_BASE =
    "https://huggingface.co/mlboydaisuke/granite-docling-v2-500m-LiteRT-LM/resolve/4a53043f3149ef80659161fedfaea1f408e261be/"

  fun obtain(dir: File, progress: (String) -> Unit): File {
    val target = File(dir, NAME)
    val downloaded = !target.exists()
    if (downloaded) {
      val part = File(dir, "$NAME.part")
      if (part.length() > SIZE) check(part.delete())
      while (part.length() < SIZE) fetch(part, progress)
      Files.move(part.toPath(), target.toPath(), ATOMIC_MOVE)
    }
    progress("Checking model…")
    try {
      ModelFileVerifier.verify(target, SIZE, SHA)
    } catch (failure: IllegalStateException) {
      if (downloaded) target.delete()
      throw failure
    }
    return target
  }

  private fun fetch(part: File, progress: (String) -> Unit) {
    val offset = part.length()
    val connection = URL(URL_BASE + NAME).openConnection() as HttpURLConnection
    try {
      connection.connectTimeout = 20000
      connection.readTimeout = 60000
      connection.setRequestProperty("Accept-Encoding", "identity")
      if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
      val end =
        when (val status = connection.responseCode) {
          200 -> SIZE
          206 -> {
            val range =
              Regex("""bytes (\d+)-(\d+)/(\d+)""")
                .matchEntire(connection.getHeaderField("Content-Range").orEmpty())
            check(
              range != null &&
                range.groupValues[1].toLong() == offset &&
                range.groupValues[3].toLong() == SIZE
            ) {
              "Invalid model download range."
            }
            (range.groupValues[2].toLong() + 1).also { check(it in (offset + 1)..SIZE) }
          }
          else -> error("Model download returned HTTP $status.")
        }
      val append = connection.responseCode == 206
      var received = if (append) offset else 0L
      var percent = -1
      connection.inputStream.buffered().use { input ->
        FileOutputStream(part, append).buffered().use { out ->
          val buffer = ByteArray(128 * 1024)
          while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            received += count
            check(received <= end) { "Model download exceeded its expected size." }
            out.write(buffer, 0, count)
            val current = (100 * received / SIZE).toInt()
            if (current != percent) {
              percent = current
              progress("Downloading model · $percent%")
            }
          }
        }
      }
      check(received == end) { "Download interrupted. Tap Retry to resume." }
    } finally {
      connection.disconnect()
    }
  }
}
