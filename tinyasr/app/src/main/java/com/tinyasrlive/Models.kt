package com.tinyasrlive

import android.content.Context
import org.json.JSONArray
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

internal val worker = Executors.newSingleThreadExecutor()

/** A language as the list shows it: its name, its pack, and its place in the pack. */
internal class Language(val name: String, val code: String, val pack: Pack, val index: Int) {
    override fun toString() = name
}

internal class Pack(val name: String, val sizes: Map<String, Long>)

internal object Models {
    const val GPU = "encoder_fp16.tflite"
    const val CPU = "encoder_int4.tflite"
    private const val BASE = "https://huggingface.co/litert-community/TinyASR/resolve/main/"

    /** The table packs.json: every pack with its languages and the size of its files. */
    fun languages(context: Context): List<Language> {
        val packs = JSONArray(context.assets.open("packs.json").bufferedReader().readText())
        return (0 until packs.length()).flatMap { i ->
            val item = packs.getJSONObject(i)
            val files = item.getJSONObject("files")
            val pack = Pack(item.getString("pack"), files.keys().asSequence().associateWith { files.getLong(it) })
            val names = item.getJSONArray("languages")
            (0 until names.length()).map { k ->
                val language = names.getJSONArray(k)
                Language(language.getString(1), language.getString(0), pack, k)
            }.filter { it.name.isNotEmpty() } // no name: another pack lists this language
        }.sortedBy { it.name }
    }

    fun root(context: Context): File = requireNotNull(context.getExternalFilesDir(null))

    private fun files(pack: Pack, gpu: Boolean) = pack.sizes.filterKeys { it != if (gpu) CPU else GPU }

    fun bytes(pack: Pack, gpu: Boolean) = files(pack, gpu).values.sum()

    fun ready(root: File, pack: Pack, gpu: Boolean) =
        files(pack, gpu).all { (file, size) -> File(root, "${pack.name}/$file").length() == size }

    /** Downloads what is missing. A stopped download goes on where it was. */
    fun download(root: File, pack: Pack, gpu: Boolean, stop: () -> Boolean, progress: (Int) -> Unit) {
        val total = bytes(pack, gpu)
        var done = 0L
        var last = -1
        for ((file, size) in files(pack, gpu)) {
            val target = File(root, "${pack.name}/$file")
            if (target.length() != size) {
                target.parentFile!!.mkdirs()
                val part = File("$target.part")
                if (part.length() >= size) check(part.delete())
                fetch("$BASE${pack.name}/$file", part, size, stop) { n ->
                    val percent = ((done + n) * 100 / total).toInt()
                    if (percent != last) progress(percent)
                    last = percent
                }
                if (stop()) return
                check(part.length() == size && part.renameTo(target)) { "Could not finish $file." }
            }
            done += size
        }
    }

    private fun fetch(url: String, part: File, size: Long, stop: () -> Boolean, progress: (Long) -> Unit) {
        val offset = part.length()
        val conn = URL(url).openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 15000
            conn.readTimeout = 15000
            conn.setRequestProperty("Accept-Encoding", "identity")
            if (offset > 0) conn.setRequestProperty("Range", "bytes=$offset-")
            val start = when (val code = conn.responseCode) {
                200 -> 0L
                206 -> offset.also { check(conn.getHeaderField("Content-Range") == "bytes $it-${size - 1}/$size") }
                else -> error("Could not download the model (HTTP $code).")
            }
            conn.inputStream.use { input ->
                RandomAccessFile(part, "rw").use { out ->
                    out.setLength(start)
                    out.seek(start)
                    val block = ByteArray(65536)
                    while (!stop()) {
                        val n = input.read(block)
                        if (n < 0) break
                        check(out.filePointer + n <= size) { "The file on the server is larger than expected." }
                        out.write(block, 0, n)
                        progress(out.filePointer)
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }
}
