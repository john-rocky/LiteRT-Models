package com.pockettts

import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.round

internal val worker = Executors.newSingleThreadExecutor()

internal object Models {
    // The files of one model version stay together. Tables of another version have the same names and sizes.
    const val FOLDER = "english_2026-10"
    private const val base =
        "https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT/resolve/main/$FOLDER/"

    private val sizes = mapOf("alba" to 3121156L, "marius" to 3121156L, "javert" to 3072004L, "charles" to 3096580L, "mary" to 2973700L, "eve" to 3072004L, "caro_davy" to 2531332L)

    val files = linkedMapOf(
        "pocket_lm_multi_fp16.tflite" to 151862692L,
        "pt_flow_head_fp16.tflite" to 18025296L,
        "pocket_mimi_stream_fp16.tflite" to 12712604L,
        "pocket_seanet_stream_fp16.tflite" to 7984436L,
        "pt_rope_f32.bin" to 524288L,
        "pt_embed_f16.bin" to 8194048L,
        "pt_input_linear_f32.bin" to 131072L,
        "pt_bos_input_f32.bin" to 4096L,
        "pt_neutral_latent_f32.bin" to 128L,
        "pt_tokenizer.tsv" to 126498L
    ).apply {
        for (v in PocketTts.VOICES) {
            put("voices/pt_voice_$v.bin", sizes.getValue(v))
        }
    }

    fun ready(root: File) = files.all { (path, size) -> File(root, path).length() == size }

    fun download(root: File, stop: () -> Boolean, progress: (Int) -> Unit) {
        var done = 0L
        val total = files.values.sum()
        var last = -1

        for ((path, size) in files) {
            if (stop()) return
            val target = File(root, path)

            if (target.length() != size) {
                target.parentFile!!.mkdirs()
                val part = File(root, "$path.part")
                if (part.length() >= size) check(part.delete())
                val offset = part.length()
                val conn = URL(base + path).openConnection() as HttpURLConnection

                try {
                    conn.connectTimeout = 15000
                    conn.readTimeout = 15000
                    conn.setRequestProperty("Accept-Encoding", "identity")
                    if (offset > 0) conn.setRequestProperty("Range", "bytes=$offset-")

                    val start = when (val code = conn.responseCode) {
                        200 -> 0L
                        206 -> {
                            check(conn.getHeaderField("Content-Range") ==
                                "bytes $offset-${size-1}/$size")
                            offset
                        }
                        else -> error("Could not download $path (HTTP $code).")
                    }

                    val length = conn.contentLengthLong
                    check(length < 0 || length == size - start) {
                        "Unexpected size for $path."
                    }

                    conn.inputStream.use { input ->
                        RandomAccessFile(part, "rw").use { out ->
                            out.setLength(start)
                            out.seek(start)
                            val block = ByteArray(65536)

                            while (!stop()) {
                                val n = input.read(block)
                                if (n < 0) break
                                check(out.filePointer + n <= size) { "$path is too large." }
                                out.write(block, 0, n)
                                val percent = ((done + out.filePointer) * 100 / total).toInt()
                                if (last != percent) progress(percent)
                                last = percent
                            }
                        }
                    }

                    if (stop()) return
                    check(part.length() == size && part.renameTo(target)) {
                        "Could not finish $path."
                    }
                } finally {
                    conn.disconnect()
                }
            }
            done += size
        }
    }
}

internal class Wav(file: File) : AutoCloseable {
    private val out = RandomAccessFile(file, "rw")
    private val buf = ByteBuffer.allocate(5760).order(ByteOrder.LITTLE_ENDIAN)

    init {
        out.setLength(0)
        out.seek(44)
    }

    fun append(piece: FloatArray) {
        require(piece.size <= 2880)
        buf.clear()
        for (v in piece) {
            check(v.isFinite())
            buf.putShort(round(v * 32768).toInt().coerceIn(-32768, 32767).toShort())
        }
        out.write(buf.array(), 0, buf.position())
    }

    override fun close() {
        out.use {
            val size = (it.filePointer - 44).toInt()
            buf.clear()
            buf.put("RIFF".toByteArray()).putInt(36 + size).put("WAVEfmt ".toByteArray())
            buf.putInt(16).putShort(1).putShort(1).putInt(24000).putInt(48000)
            buf.putShort(2).putShort(16).put("data".toByteArray()).putInt(size)
            it.seek(0)
            it.write(buf.array(), 0, 44)
        }
    }
}
