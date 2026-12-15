package com.johnrocky.photosearch

import com.google.gson.Gson
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

// Runs against the same compiled classes used by the Android application.
private fun decode(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

private fun floats(data: ByteArray) =
    FloatArray(data.size / 4).also { decode(data).asFloatBuffer().get(it) }

private fun bytes(v: FloatArray) = ByteArray(v.size * 4).also { decode(it).asFloatBuffer().put(v) }

private fun bytes(v: IntArray) = ByteArray(v.size * 4).also { decode(it).asIntBuffer().put(v) }

fun main(args: Array<String>) {
    val work = File(args[0])
    val vectors = File(work, "vectors").apply { mkdirs() }
    if (args[1] == "rank") {
        val ids =
            File(args[2])
                .readLines()
                .drop(1)
                .filter { it.substringAfterLast('\t') == "include" }
                .map { it.substringBefore('\t') }
        val gallery = ids.associateWith { floats(File(vectors, "$it.f32").readBytes()) }
        val results =
            File(work, "queries.tsv")
                .readLines()
                .filter { it.startsWith("Q") }
                .associate { row ->
                    val (id, phrase) = row.split('\t')
                    id to
                        mapOf(
                            "query" to phrase,
                            "hits" to rank(floats(File(vectors, "$id.f32").readBytes()), gallery),
                        )
                }
        File(work, "linux-ranks.json").writeText(Gson().toJson(results) + "\n")
        return
    }

    val proc =
        ProcessBuilder(args[1], args[2], args[3])
            .redirectError(ProcessBuilder.Redirect.INHERIT)
            .start()
    try {
        val send = proc.outputStream.buffered()
        val receive = proc.inputStream.buffered()
        fun call(code: Char, size: Int, vararg inputs: ByteArray): ByteArray {
            send.write(code.code)
            inputs.forEach(send::write)
            send.flush()
            return receive.readNBytes(size * 4).also {
                check(it.size == size * 4) { "Truncated $code response" }
            }
        }
        for (line in File(work, "queries.tsv").readLines()) {
            val id = line.substringBefore('\t')
            val actual = File(work, "inputs/$id.tokens").readBytes()
            File(vectors, "$id.f32").writeBytes(call('T', 1024, actual))
            println("$id embedded")
        }
        for (line in File(work, "reference-photos.tsv").readLines()) {
            val id = line.substringBefore('\t')
            val input = decode(File(work, "inputs/$id.frame").readBytes())
            val rgb = ByteArray(3 * 448 * 448 * 4).also(input::get)
            val patch = ByteArray(1024 * 4).also(input::get)
            val mask = ByteArray(1024 * 4).also(input::get)
            val merged = floats(call('V', 256 * 1024, rgb, patch))
            val p = IntArray(1024).also { decode(patch).asIntBuffer().get(it) }
            val frame =
                Frame(
                    FloatArray(0),
                    (0 until 32).count { p[it * 32] == 1 } * 14,
                    (0 until 32).count { p[it] == 1 } * 14,
                )
            check(mask.contentEquals(bytes(frame.rowMask)))
            check(
                input.remaining() == frame.sources.size * 4 && frame.sources.all { it == input.int }
            )
            File(vectors, "$id.f32")
                .writeBytes(call('P', 1024, bytes(frame.poolInput(merged)), mask))
            println("$id embedded")
        }
        send.close()
        check(proc.waitFor() == 0)
    } finally {
        proc.destroy()
    }
}
