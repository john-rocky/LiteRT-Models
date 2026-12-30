// SPDX-License-Identifier: MIT
// Copyright (c) 2026 john-rocky
package com.pockettts

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import java.util.UUID
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.Normalizer
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors
import kotlin.math.*

class PocketTts(
    private val folder: File,
    threads: Int = 4,
    private val cacheDir: File? = null,
    overlap: Boolean = false
) : AutoCloseable {
    companion object {
        val VOICES = listOf("alba", "caro_davy", "charles", "eve", "javert", "marius", "mary")
        private const val LEAD = 960 // samples kept in front of the voice, 40 ms

        private fun bytes(file: File) =
            ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)

        private fun direct(count: Int) =
            ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder())

        private fun half(s: Short): Float {
            val bits = s.toInt() and 65535
            val exp = (bits ushr 10) and 31
            val m = bits and 1023
            val v = if (exp == 0) m / 16777216f
                else Float.fromBits(((exp + 112) shl 23) or (m shl 13))
            return if (s < 0) -v else v
        }
    }

    val voices: List<String> get() = VOICES

    data class Time(val calls: Int, val ms: Double)

    data class Result(
        val firstMs: Long?,
        val totalMs: Double,
        val seconds: Double,
        val graphs: Map<String, Time>,
        val tokens: List<List<Int>>,
        val stopped: Boolean
    )

    internal class Tokenizer(file: File) {
        private class Node {
            val children = HashMap<Char, Node>()
            var score = 0f
            var id = -1
        }

        private val root = Node()
        private val fallback = IntArray(256)
        private var penalty = 0f

        init {
            var total = 0
            file.forEachLine {
                val (id, type, score, word) = it.split('\t', limit = 4)
                require(id.toInt() == total++) { "Damaged $file" }
                if (type == "6") fallback[word.substring(3, 5).toInt(16)] = id.toInt()
                if (type == "1") {
                    var n = root
                    for (ch in word) n = n.children.getOrPut(ch) { Node() }
                    n.id = id.toInt()
                    n.score = score.toFloat()
                    penalty = min(penalty, n.score)
                }
            }
            require(total == 4000) { "Incomplete $file" }
            penalty -= 10f
        }

        private fun encode(sentence: String): List<Int> {
            val s = "▁" + sentence.replace(' ', '▁')
            val score = FloatArray(s.length + 1) { Float.NEGATIVE_INFINITY }
            val prev = IntArray(score.size)
            val ids = IntArray(score.size)
            score[0] = 0f

            for (i in s.indices) {
                if (!score[i].isFinite()) continue

                fun offer(end: Int, id: Int, value: Float) {
                    if (score[i] + value > score[end]) {
                        score[end] = score[i] + value
                        ids[end] = id
                        prev[end] = i
                    }
                }

                val next = i + Character.charCount(s.codePointAt(i))
                var node = root
                var single = false
                for (j in i until s.length) {
                    node = node.children[s[j]] ?: break
                    if (node.id >= 0) {
                        if (j + 1 == next) single = true
                        offer(j + 1, node.id, node.score)
                    }
                }
                if (!single) offer(next, -1, penalty)
            }

            val out = ArrayList<Int>()
            var i = s.length
            while (i > 0) {
                if (ids[i] >= 0) out.add(ids[i])
                else for (b in s.substring(prev[i], i).toByteArray().reversed()) {
                    out.add(fallback[b.toInt() and 255])
                }
                i = prev[i]
            }
            out.reverse()
            return out
        }

        /** What the author's program does to a text: straight quotes, a capital letter first, a mark at the end. */
        fun prepare(raw: String): String {
            var text = Normalizer.normalize(raw, Normalizer.Form.NFKC)
                .replace(Regex("[\u2018\u2019]"), "'").replace(Regex("[\u201c\u201d]"), "\"")
                .replace(Regex("[\\p{Z}\\u0009-\\u000d\\u001c-\\u001f\\u0085]+"), " ")
                .trim(' ')
            val i = text.length - text.trimStart('"', '\'', '(', '[').length
            if (i < text.length) text = text.substring(0, i) + text[i].uppercase() + text.substring(i + 1)
            val core = text.trimEnd('"', '\'', ')', ']', ' ')
            if (core.isNotEmpty() && core.last() !in ".!?") {
                val body = core.trimEnd(',', ';', ':', '-', '\u2013', '\u2014', ' ')
                text = if (body == core) "$text." else   // a comma or a dash at the end becomes the mark
                    body + (if (body.isNotEmpty() && body.last() in ".!?") "" else ".") + text.substring(core.length)
            }
            return text
        }

        /** Parts of at most 50 word pieces, cut at the ends of sentences where that is possible. */
        fun chunks(text: String): List<Part> {
            val clean = prepare(text)
            val result = ArrayList<Part>()
            var group = ArrayList<Int>()
            var words = 0
            if (clean.isEmpty()) return result

            for (s in clean.split(Regex("(?<=[.!?]) "))) {
                val ids = encode(s)
                if (group.isNotEmpty() && group.size + ids.size > 50) {
                    result.add(Part(group, words))
                    group = ArrayList()
                    words = 0
                }
                words += s.split(' ').size
                for (id in ids) {
                    if (group.size == 50) {
                        result.add(Part(group, words))
                        group = ArrayList()
                    }
                    group.add(id)
                }
            }
            if (group.isNotEmpty()) result.add(Part(group, words))
            return result
        }
    }

    internal class Part(val ids: List<Int>, val words: Int)

    internal class Random(seed: Int) {
        private val mt = IntArray(624)
        private var index = 624
        private var saved = Double.NaN

        init {
            mt[0] = seed
            for (i in 1..623) {
                val x = mt[i - 1]
                mt[i] = 1812433253 * (x xor (x ushr 30)) + i
            }
        }

        private fun word(): Int {
            if (index == 624) {
                for (i in mt.indices) {
                    val y = (mt[i] and Int.MIN_VALUE) or
                        (mt[(i + 1) % 624] and Int.MAX_VALUE)
                    mt[i] = mt[(i + 397) % 624] xor (y ushr 1) xor
                        (if (y and 1 == 0) 0 else 0x9908b0df.toInt())
                }
                index = 0
            }
            var x = mt[index++]
            x = x xor (x ushr 11)
            x = x xor ((x shl 7) and 0x9d2c5680.toInt())
            x = x xor ((x shl 15) and 0xefc60000.toInt())
            return x xor (x ushr 18)
        }

        private fun uniform() =
            ((word() ushr 5) * 67108864.0 + (word() ushr 6)) / 9007199254740992.0

        fun normal(): Float {
            if (!saved.isNaN()) return saved.toFloat().also { saved = Double.NaN }
            while (true) {
                val x = 2 * uniform() - 1
                val y = 2 * uniform() - 1
                val r = x * x + y * y
                if (r >= 1 || r == 0.0) continue
                val scale = sqrt(-2 * ln(r) / r)
                saved = scale * x
                return (scale * y).toFloat()
            }
        }

        fun noise() = normal() * sqrt(0.3).toFloat()
    }

    internal class Window(file: File) {
        private val table = bytes(file).asFloatBuffer()
        val cos = FloatArray(1024)
        val sin = FloatArray(1024)
        val mask = FloatArray(16 * 320)
        val start = IntArray(4)

        fun base(j: Int) = max(0, j / 32 * 32 - 32)

        fun set(p: Int): Boolean {
            table.position(p * 1024)
            table.get(cos)
            table.position((64 + p) * 1024)
            table.get(sin)
            val at = if (p < 20) 16 * p else 256 + p % 4 * 16
            start[2] = at
            mask.fill(-10000f)
            for (r in 0..15) {
                val end = at + r + 1
                mask.fill(0f, r * 320 + max(0, end - 250), r * 320 + end)
            }
            return p >= 20 && p % 4 == 0
        }
    }

    private val owned = ArrayList<AutoCloseable>()

    private fun <T : AutoCloseable> keep(x: T): T =
        x.also { synchronized(owned) { owned.add(it) } }

    private val count = if (overlap) min(2, threads) else threads
    private val pool = if (overlap) Executors.newSingleThreadExecutor() else null
    private var busy = false
    private var closed = false

    private fun model(name: String): CompiledModel {
        val file = File(folder, name)
        require(file.isFile && file.canRead()) { "Missing or unreadable $file" }

        fun build(weights: File?): CompiledModel {
            val options = CompiledModel.Options(Accelerator.CPU)
            options.cpuOptions = CompiledModel.CpuOptions(count, null, weights?.absolutePath)
            return keep(CompiledModel.create(file.absolutePath, options, null))
        }

        val dir = cacheDir ?: return build(null)
        val kept = File(dir, "$name-${file.length()}-${file.lastModified()}-2.5.0.xnn")
        if (kept.isFile) return build(kept)
        if (!(dir.mkdirs() || dir.isDirectory) || dir.usableSpace < 3 * file.length()) return build(null)
        dir.listFiles { f -> f.name.startsWith("$name-") }?.forEach { it.delete() }   // laid out for an older copy

        // Only a finished file gets the name that the next start looks for.
        val part = File(dir, UUID.randomUUID().toString())
        return try {
            build(part).also { part.renameTo(kept) }
        } catch (e: Exception) {
            build(null)
        } finally {
            part.delete()
        }
    }

    internal class Block(val cap: Int, val p: Int) {
        companion object {
            fun width(n: Int) = when {
                n >= 32 -> 32
                n >= 4 -> 8
                else -> 1
            }
        }

        val packed = direct(96 * p * 64)
        val data = packed.asFloatBuffer()
        val x = FloatArray(p * 1024)
        val cos = FloatArray(p * 64)
        val sin = FloatArray(p * 64)
        val positions = IntArray(p)
        val mask = FloatArray(16 * p * (cap + p))

        fun set(pos: Int, count: Int) {
            require(count in 1..p && pos >= 0 && pos + count <= cap)
            mask.fill(-10000f)
            for (r in 0 until p) {
                val last = min(r, count - 1)
                positions[r] = pos + last
                for (h in 0..15) {
                    val base = (h * p + r) * (cap + p)
                    mask.fill(0f, base, base + pos)
                    mask.fill(0f, base + cap, base + cap + last + 1)
                }
            }
        }
    }

    private val shared = HashMap<Int, List<TensorBuffer>>()

    private inner class Graph(
        val model: CompiledModel,
        val key: String = "<placeholder signature>",
        val cap: Int = 0,
        val p: Int = 1
    ) {
        val block by lazy { Block(cap, p) }
        val input by lazy {
            if (cap == 0) model.createInputBuffers(key).map { keep(it) }.toMutableList()
            else {
                fun port(i: Int, signature: String) =
                    keep(model.createInputBuffer("p" + i.toString().padStart(2, '0'), signature))
                val cache = shared.getOrPut(cap) { (4..15).map { port(it, "step$cap") } }
                MutableList(4) { port(it, key) }.apply { addAll(cache) }
            }
        }
        val output by lazy { model.createOutputBuffers(key).map { keep(it) }.toMutableList() }
        var calls = 0
        var ns = 0L

        fun run() {
            val t = System.nanoTime()
            model.run(input, output, key)
            ns += System.nanoTime() - t
            calls++
        }
    }

    private fun floats(name: String): FloatArray {
        val b = bytes(File(folder, "pt_$name.bin")).asFloatBuffer()
        return FloatArray(b.remaining()).also { b.get(it) }
    }

    private val tokenizer = Tokenizer(File(folder, "pt_tokenizer.tsv"))
    private val emb = bytes(File(folder, "pt_embed_f16.bin")).asShortBuffer()
    private val w = floats("input_linear_f32")
    private val bos = floats("bos_input_f32")
    private val neutral = floats("neutral_latent_f32")
    private val window = Window(File(folder, "pt_rope_f32.bin"))
    private val cs = Array(512) { FloatArray(64) }
    private val sn = Array(512) { FloatArray(64) }
    private val graphs = linkedMapOf<String, Graph>()
    private val head: Graph
    private val tx: Graph
    private val sea: Graph

    private val kv = Array(12) { direct(16 * 512 * 64) }
    private val rows = kv.map { it.asFloatBuffer() }
    private val scratch = FloatArray(512 * 64)
    private val x = FloatArray(1024)
    private val products = FloatArray(32)
    private val noise = FloatArray(32)

    private fun project(z: FloatArray) {
        for (i in x.indices) {
            val a = products
            for (k in 0..31) a[k] = z[k] * w[i * 32 + k]
            var n = 16
            while (n >= 4) {
                for (k in 0 until n) a[k] += a[k + n]
                n /= 2
            }
            x[i] = (a[0] + a[1]) + (a[2] + a[3])
        }
    }

    private inner class Sequence(
        part: Part,
        val prompt: FloatArray,
        val rng: Random
    ) {
        val ids = part.ids
        val tail = if (part.words <= 4) 5 else 3   // a very short text needs longer to fade out
        var pos = prompt.size / (192 * 64)
        var cap = 0
        var j = -ids.size
        var stop = 200

        private fun grow(end: Int) {
            val old = cap
            cap = when {
                end <= 128 -> 128
                end <= 256 -> 256
                else -> 512
            }
            for (l in rows.indices) {
                kv[l].clear()
                kv[l].limit(16 * cap * 64 * 4)
                val dst = rows[l]

                // Expand backwards so unread heads survive a stride change.
                for (h in 15 downTo 0) {
                    if (old == 0) {
                        prompt.copyInto(scratch, 0, (16*l+h)*pos*64, (16*l+h+1)*pos*64)
                    } else {
                        dst.position(h * old * 64)
                        dst.get(scratch, 0, pos * 64)
                    }
                    scratch.fill(0f, pos * 64, cap * 64)
                    dst.position(h * cap * 64)
                    dst.put(scratch, 0, cap * 64)
                }
            }
        }

        fun next(): FloatArray? {
            while (j < 200) {
                val p = Block.width(-j)
                val count = if (j < 0) min(p, -j) else 1
                if (pos + count > cap) grow(pos + count)
                val g = graphs.getValue(if (p == 1) "step$cap" else "prefill${p}_$cap")
                val b = g.block
                b.set(pos, count)
                for (r in 0 until p) {
                    cs[b.positions[r]].copyInto(b.cos, r * 64)
                    sn[b.positions[r]].copyInto(b.sin, r * 64)
                }
                if (j < 0) {
                    for (r in 0 until count) {
                        val offset = ids[ids.size + j + r] * 1024
                        for (i in x.indices) b.x[r * 1024 + i] = half(emb.get(offset + i))
                    }
                    b.x.fill(0f, count * 1024)
                }

                g.input[0].writeFloat(if (j < 0) b.x else if (j == 0) bos else x)
                g.input[1].writeFloat(b.cos)
                g.input[2].writeFloat(b.sin)
                g.input[3].writeFloat(b.mask)
                for (l in kv.indices) {
                    kv[l].rewind()
                    g.input[4+l].write(kv[l])
                }
                g.run()

                for (k in 0..1) {
                    b.packed.clear()
                    g.output[g.output.size-2+k].read(b.packed)
                    for (l in 0..5) for (h in 0..15) {
                        val dst = rows[6*k+l]
                        dst.position((h*cap + pos)*64)
                        val start = (16*l+h)*p*64
                        b.data.limit(start + count*64)
                        b.data.position(start)
                        dst.put(b.data)
                    }
                }

                pos += count
                val frame = j
                j += count
                if (frame < 0) continue

                if (stop == 200 && g.output[1].readFloat()[0] > -4f) stop = frame + tail
                if (frame == stop) break

                for (i in noise.indices) noise[i] = rng.noise()
                head.input[0] = g.output[0]
                head.input[1].writeFloat(noise)
                head.run()
                return head.output[0].readFloat().also { project(it) }
            }
            return null
        }
    }

    private val history = Array(4) { direct(8 * 320 * 64) }
    private val hist = history.map { it.asFloatBuffer() }
    private val tail = FloatArray(320 * 64)
    private val pair = FloatArray(64)
    private val features = FloatArray(8192)
    private val zeros = intArrayOf(3072, 512, 512, 256, 256, 128, 128, 128)
        .map { FloatArray(it) }

    init {
        require(threads > 0)
        for (p in cs.indices) for (d in 0..63) {
            val a = p * 10000.0.pow(-(d % 32) / 32.0)
            cs[p][d] = cos(a).toFloat()
            sn[p][d] = sin(a).toFloat()
        }

        try {
            val lm = model("pocket_lm_multi_fp16.tflite")
            for (c in listOf(128, 256, 512)) for (p in listOf(1, 8, 32)) {
                val key = if (p == 1) "step$c" else "prefill${p}_$c"
                graphs[key] = Graph(lm, key, c, p)
            }
            head = Graph(model("pt_flow_head_fp16.tflite"), "serving_default")
            tx = Graph(model("pocket_mimi_stream_fp16.tflite"))
            sea = Graph(model("pocket_seanet_stream_fp16.tflite"))
            graphs.putAll(mapOf("head" to head, "tx" to tx, "sea" to sea))
        } catch (e: Throwable) {
            close()
            throw e
        }
    }

    private fun decode(z: List<FloatArray>, j: Int): FloatArray {
        if (j == 0) for (k in zeros.indices) sea.input[k+1].writeFloat(zeros[k])
        val base = window.base(j)
        val reset = j == 0 || (j >= 64 && j % 32 == 0)

        if (reset) {
            tail.fill(0f)
            for (b in hist) {
                b.clear()
                repeat(8) { b.put(tail) }
            }
        }

        // Recreate the block's attention history without advancing SEANet.
        for (i in (if (reset) base else j)..j) {
            z[i].copyInto(pair)
            z[i+1].copyInto(pair, 32)

            if (window.set(i - base)) {
                for (b in hist) for (h in 0..7) {
                    val start = h * 320 * 64
                    b.position(start + 64 * 64)
                    b.get(tail, 0, 256 * 64)
                    b.position(start)
                    b.put(tail, 0, 256 * 64)
                }
            }

            tx.input[0].writeFloat(pair)
            tx.input[1].writeFloat(window.cos)
            tx.input[2].writeFloat(window.sin)
            tx.input[3].writeFloat(window.mask)
            tx.input[4].writeInt(window.start)
            for (k in history.indices) tx.input[5+k].write(history[k])
            tx.run()

            for (k in hist.indices) {
                val data = tx.output[1+k].readFloat()
                for (h in 0..7) {
                    hist[k].position((h*320 + window.start[2])*64)
                    hist[k].put(data, h*1024, 1024)
                }
            }
        }

        val f = tx.output[0].readFloat()
        for (i in f.indices) features[(i % 16)*512 + i/16] = f[i]
        sea.input[0].writeFloat(features)
        sea.run()

        // Each convolution tail has the same input and output shape.
        for (i in 1..8) {
            val old = sea.input[i]
            sea.input[i] = sea.output[i]
            sea.output[i] = old
        }
        return sea.output[0].readFloat()
    }

    private var lastVoice = ""
    private var lastPrompt = FloatArray(0)

    private fun prompt(voice: String): FloatArray {
        if (voice != lastVoice) {
            val data = bytes(File(folder, "voices/pt_voice_$voice.bin"))
            val n = data.int
            require(n in 1..262 && data.remaining() == 192*n*64*2)
            lastPrompt = FloatArray(192*n*64) { half(data.short) }
            lastVoice = voice
        }
        return lastPrompt
    }

    fun speak(
        text: String,
        voice: String = "alba",
        seed: Int = 0,
        skipSilence: Boolean = true, // the model starts with a short silence before the first word
        onPiece: (FloatArray) -> Boolean
    ): Result {
        synchronized(this) {
            check(!closed && !busy) { "PocketTts is closed or busy" }
            require(voice in voices) { "Unknown voice $voice. Choose from $voices" }
            busy = true
        }

        try {
            val start = System.nanoTime()
            fun elapsed() = (System.nanoTime() - start) / 1e6
            val chunks = tokenizer.chunks(text)
            val rng = Random(seed)
            val prompt = prompt(voice)

            for (g in graphs.values) {
                g.calls = 0
                g.ns = 0L
            }

            var frames = 0
            var first: Long? = null
            var stopped = false
            var quiet = if (skipSilence) FloatArray(0) else null
            var length = 0

            loop@ for (part in chunks) {
                val seq = Sequence(part, prompt, rng)
                val z = arrayListOf(neutral)
                var latent = seq.next()

                while (latent != null) {
                    z.add(latent)
                    val future = if (frames == 0 || pool == null) null
                        else CompletableFuture.supplyAsync({ seq.next() }, pool)

                    val keepGoing = try {
                        var samples = decode(z, z.size - 2)
                        frames++
                        quiet?.let {
                            val both = it + samples
                            val at = both.indexOfFirst { x -> abs(x) > 0.01f }
                            samples = if (at < 0) FloatArray(0) else both.copyOfRange(max(0, at - LEAD), both.size)
                            quiet = if (at < 0) both.copyOfRange(max(0, both.size - LEAD), both.size) else null
                        }
                        length += samples.size
                        if (samples.isEmpty()) true else {
                            if (first == null) first = elapsed().toLong()
                            onPiece(samples)
                        }
                    } finally {
                        future?.join()
                    }

                    if (!keepGoing) {
                        stopped = true
                        break@loop
                    }
                    latent = if (future == null) seq.next() else future.join()
                }
            }

            return Result(
                first,
                elapsed(),
                length / 24000.0,
                graphs.mapValues { Time(it.value.calls, it.value.ns / 1e6) },
                chunks.map { it.ids },
                stopped
            )
        } finally {
            synchronized(this) { busy = false }
        }
    }

    @Synchronized
    override fun close() {
        check(!busy) { "Stop the reading and wait for speak to return before close" }
        if (closed) return
        closed = true
        pool?.shutdown()
        for (item in owned.asReversed()) runCatching { item.close() }
        owned.clear()
    }
}
