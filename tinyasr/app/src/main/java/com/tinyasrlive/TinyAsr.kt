package com.tinyasrlive

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

/** One recognized piece of text and its place in 40 ms steps. */
internal class Token(val id: Int, val step: Int)

/**
 * One TinyASR language pack: the encoder on the GPU (or the CPU), decoder, joiner and search on the CPU.
 * Not thread-safe: use it from one thread.
 */
internal class TinyAsr(dir: File, val gpu: Boolean, cache: File? = null, threads: Int = 4) : AutoCloseable {
    private val config = JSONObject(File(dir, "config.json").readText())
    private val runtime = config.getJSONObject("runtime_config")
    private val text = config.getJSONObject("text_config")
    private val context = runtime.getInt("context")
    val languages = List(runtime.getInt("n_langs")) { text.getString("lang.$it") }
    val pieces = JSONArray(File(dir, "tokens.json").readText()).let { a -> Array(a.length()) { a.getString(it) } }
    private val allowed = arrayOfNulls<IntArray>(languages.size)

    private val open = ArrayList<AutoCloseable>()
    private fun <T : AutoCloseable> T.keep() = also { open.add(it) }

    private inner class Window(val seconds: Int) {
        private val key = "encode_${seconds}s"
        val steps = seconds * 50 / 8 * 8
        val frames = 2 * steps + 7
        private val names = listOf("args_0", "args_1", "args_2")
        private val inputs: Map<String, TensorBuffer> = names.associateWith { encoder.createInputBuffer(it, key).keep() }
        private val outputs: Map<String, TensorBuffer> = mapOf("output_0" to encoder.createOutputBuffer("output_0", key).keep())
        val features = FloatArray(frames * Mel.BINS)
        private val mask = FloatArray(steps)
        private val one = FloatArray(16)

        fun run(used: Int, language: Int): FloatArray {
            features.fill(Mel.SILENCE, (2 * used + 7) * Mel.BINS)
            for (i in mask.indices) mask[i] = if (i < used) 1f else 0f
            for (i in one.indices) one[i] = if (i == language) 1f else 0f
            inputs.getValue("args_0").writeFloat(features)
            inputs.getValue("args_1").writeFloat(mask)
            inputs.getValue("args_2").writeFloat(one)
            encoder.run(inputs, outputs, key)
            return outputs.getValue("output_0").readFloat()
        }
    }

    private val encoder: CompiledModel
    private val windows: List<Window>
    private val decoder: Net
    private val joiner: Net
    private val joiner4: Net // the same for up to four candidates at once

    init {
        try {
            val file = File(dir, if (gpu) Models.GPU else Models.CPU)
            val options = CompiledModel.Options(if (gpu) Accelerator.GPU else Accelerator.CPU)
            if (gpu) {
                cache?.mkdirs()
                // One copy of the weights for all window lengths; the compiled programs are kept for the next start.
                options.gpuOptions = CompiledModel.GpuOptions(
                    constantTensorSharing = true,
                    serializationDir = cache?.absolutePath,
                    modelCacheKey = cache?.let { "${dir.name}_${file.length()}_${file.lastModified()}" },
                    serializeProgramCache = cache?.let { true }
                )
            } else {
                options.cpuOptions = CompiledModel.CpuOptions(threads)
            }
            encoder = CompiledModel.create(file.absolutePath, options).keep()
            windows = SECONDS.map { Window(it) }
            fun open(name: String) = Interpreter(File(dir, name), Interpreter.Options().setNumThreads(1)).keep()
            decoder = Net(open("decoder.tflite"), "serving_default")
            val file4 = open("joiner.tflite")
            joiner = Net(file4, "serving_default")
            joiner4 = Net(file4, "four")
        } catch (e: Throwable) {
            close()
            throw e
        }
    }

    override fun close() {
        open.asReversed().forEach { it.close() }
        open.clear()
    }

    /** One signature of a small graph on one CPU thread, with its inputs and outputs in the order of their names. */
    private class Net(private val vm: Interpreter, private val key: String) {
        private val names = vm.getSignatureInputs(key).sortedBy { it.substringAfterLast('_').toInt() }
        private val results = vm.getSignatureOutputs(key).sortedBy { it.substringAfterLast('_').toInt() }
        val inputs = names.map { bytes(vm.getInputTensorFromSignature(it, key).numBytes()) }
        val outputs = results.map { bytes(vm.getOutputTensorFromSignature(it, key).numBytes()) }
        private val from = HashMap<String, Any>().apply { names.forEachIndexed { i, n -> put(n, inputs[i]) } }
        private val to = HashMap<String, Any>().apply { results.forEachIndexed { i, n -> put(n, outputs[i]) } }

        private fun bytes(n: Int) = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())

        fun run() {
            (inputs + outputs).forEach { it.rewind() }
            vm.runSignature(from, to, key)
            outputs.forEach { it.rewind() }
        }
    }

    class Times {
        var encoder = 0.0
        var search = 0.0
        var window = 0
        var tokens = 0
    }

    val times = Times()

    /** Number of log-mel frames for this much sound: the pause the model needs after the last word, in 160 ms steps. */
    fun frames(samples: Int): Int {
        val n = samples + TAIL
        return max(0, (n + 80 - 1120 + 2559) / 2560) * 16 + 7
    }

    val longest get() = windows.last().frames

    /** Text pieces of a sound, searched with [beam] candidates. [fill] writes the first [frames] log-mel frames to the array it gets. */
    fun recognize(frames: Int, language: Int, beam: Int = BEAM, fill: (FloatArray) -> Unit): List<Token> {
        val window = requireNotNull(windows.firstOrNull { it.frames >= frames }) { "The sound is too long." }
        val used = (frames - 7) / 2
        fill(window.features)
        val a = System.nanoTime()
        val encoded = window.run(used, language)
        val b = System.nanoTime()
        val tokens = search(encoded, used / 2, language, beam)
        times.encoder = (b - a) / 1e6
        times.search = (System.nanoTime() - b) / 1e6
        times.window = window.seconds
        times.tokens = tokens.size
        return tokens
    }

    /** Text of a whole sound that fits the longest window. */
    fun recognize(sound: FloatArray, language: Int, beam: Int = BEAM): List<Token> {
        val n = frames(sound.size)
        return recognize(n, language, beam) { out ->
            for (k in 0 until n) Mel.frame(sound, 0, sound.size, k, out, k * Mel.BINS)
        }
    }

    fun text(tokens: List<Token>) =
        tokens.filter { it.id != LANGUAGE_MARK }.joinToString("") { pieces[it.id] }.replace('▁', ' ').trim()

    class Word(var text: String, val start: Double, var end: Double) {
        val endsSentence get() = text.trimEnd().lastOrNull()?.let { it in ENDS } == true
    }

    /** Words with their times in seconds; single characters in scripts without spaces. [origin] is the time of step 0. */
    fun words(tokens: List<Token>, language: Int, origin: Double = 0.0): List<Word> {
        val spaced = languages[language].substringBefore('-') !in NO_SPACES
        val out = ArrayList<Word>()
        for (t in tokens) {
            if (t.id == LANGUAGE_MARK) continue
            val piece = pieces[t.id]
            val time = origin + t.step * 0.04
            val alone = !spaced && piece.any { it !in MARKS }
            if (out.isEmpty() || piece.startsWith('▁') || alone) {
                out.add(Word(piece.replace('▁', ' '), time, time + 0.08))
            } else {
                out.last().text += piece.replace('▁', ' ')
                out.last().end = time + 0.08
            }
        }
        return out
    }

    /** The pieces that a language may write: the shared ones, its own, and no letters of the other languages. */
    private fun allowed(language: Int) = allowed[language] ?: run {
        val shared = runtime.getInt("shared")
        val size = runtime.getInt("lang_size")
        val end = if (language == 0 || runtime.optInt("first_block_all", 1) != 0) shared + size else shared
        val own = if (language == 0) IntRange.EMPTY else shared + language * size until shared + (language + 1) * size
        fun letters(k: Int) = text.optString("lang.$k.own").codePoints().toArray().toSet()
        val others = languages.indices.flatMap { letters(it) }.toSet() - letters(language)
        val rows = joiner.outputs.maxOf { it.capacity() } / 4 // some packs keep no scores for unused blocks
        ((0 until end) + own).filter { id -> id < rows && pieces[id].codePoints().noneMatch { it in others } }.toIntArray()
    }.also { allowed[language] = it }

    /** A text, piece by piece, with the state of the decoder after it. */
    private class Node(val before: Node?, val id: Int) {
        private val next = HashMap<Int, Node>()
        var state: List<FloatArray>? = null
        fun then(id: Int) = next.getOrPut(id) { Node(this, id) }
    }

    /** The steps where the pieces of a text began. */
    private class Path(val before: Path?, val step: Int)

    private class Candidate(val text: Node, val path: Path?, var score: Float)

    /** Adds a candidate. Equal texts at one place are joined. */
    private fun MutableMap<Node, Candidate>.offer(text: Node, path: Path?, score: Float) {
        val old = this[text]
        if (old == null) this[text] = Candidate(text, path, score)
        else old.score = max(old.score, score) + ln(1 + exp(-abs(old.score - score)))
    }

    private fun ByteBuffer.numbers() = duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer().apply { rewind() }

    private fun state(text: Node, language: Int): List<FloatArray> = text.state ?: run {
        val memory = text.before?.let { state(it, language) }
        for (b in decoder.inputs) for (i in 0 until b.capacity() step 4) b.putInt(i, 0)
        var n: Node? = text
        for (i in context - 1 downTo 0) {
            decoder.inputs[0].putInt(4 * i, n?.id ?: 0)
            n = n?.before
        }
        decoder.inputs[1].putFloat(4 * language, 1f)
        if (memory != null) for (i in 1 until memory.size) decoder.inputs[i + 1].numbers().put(memory[i]) // some packs have one
        decoder.run()
        decoder.outputs.map { b -> b.numbers().let { FloatArray(it.remaining()).also(it::get) } }
    }.also { text.state = it }

    private fun logSoftmax(x: FloatArray) {
        val most = x.max()
        var sum = 0f
        for (v in x) if (v - most > -20f) sum += exp(v - most) // the rest is too small to change the sum
        val all = most + ln(sum)
        for (i in x.indices) x[i] -= all
    }

    /** The places of the [n] largest values, largest first. */
    private fun best(x: FloatArray, n: Int): IntArray {
        val out = IntArray(n)
        var used = 0
        for (i in x.indices) {
            if (used == n && x[i] <= x[out[n - 1]]) continue
            var k = if (used < n) used++ else n - 1
            while (k > 0 && x[out[k - 1]] < x[i]) {
                out[k] = out[k - 1]
                k--
            }
            out[k] = i
        }
        return out.copyOf(used)
    }

    /** The author's search: [beam] candidate texts, each with its own place in the sound. */
    private fun search(encoded: FloatArray, steps: Int, language: Int, beam: Int): List<Token> {
        if (steps == 0) return emptyList()
        val ids = allowed(language)
        val lengths = joiner.outputs.size > 1 // packs that say how far to go
        val pieces = FloatArray(ids.size)
        val far = if (lengths) FloatArray(joiner.outputs.minOf { it.capacity() } / 4) else floatArrayOf(Float.NEGATIVE_INFINITY, 0f)
        val pairs = FloatArray(beam * far.size)
        val waiting = Array(steps) { LinkedHashMap<Node, Candidate>() }
        val done = LinkedHashMap<Node, Candidate>()
        waiting[0].offer(Node(null, 0), null, 0f)
        for (i in 0 until steps) {
            var now: LinkedHashMap<Node, Candidate> = waiting[i]
            for (round in 0..MOST) {
                if (now.isEmpty()) break
                val stay = LinkedHashMap<Node, Candidate>()
                val candidates = now.values.sortedByDescending { it.score }.take(beam)
                for ((n, c) in candidates.withIndex()) {
                    val net = if (candidates.size > 1) joiner4 else joiner
                    val row = n % FOUR
                    if (row == 0) {
                        for (r in 0 until min(FOUR, candidates.size - n)) {
                            net.inputs[0].numbers().apply { position(r * WIDTH) }.put(encoded, i * WIDTH, WIDTH)
                            net.inputs[1].numbers().apply { position(r * WIDTH) }.put(state(candidates[n + r].text, language)[0])
                        }
                        net.run()
                    }
                    val scores = net.outputs.maxBy { it.capacity() }
                    val rows = if (net === joiner) 1 else FOUR
                    val at = row * (scores.capacity() / rows)
                    for (k in ids.indices) pieces[k] = scores.getFloat(at + 4 * ids[k])
                    if (lengths) for (d in far.indices) far[d] = net.outputs.minBy { it.capacity() }.getFloat(4 * (row * far.size + d))
                    if (beam > 1) {
                        logSoftmax(pieces)
                        if (lengths) logSoftmax(far)
                    }
                    val top = best(pieces, beam)
                    pairs.fill(Float.NEGATIVE_INFINITY)
                    for ((a, k) in top.withIndex()) for (d in far.indices) {
                        if (ids[k] != 0 || d != 0) pairs[a * far.size + d] = pieces[k] + far[d]
                    }
                    for (p in best(pairs, beam)) {
                        if (pairs[p] == Float.NEGATIVE_INFINITY) continue
                        val id = ids[top[p / far.size]]
                        val to = i + p % far.size
                        val place = if (to == i) stay else if (to < steps) waiting[to] else done
                        if (id == 0) place.offer(c.text, c.path, c.score + pairs[p])
                        else place.offer(c.text.then(id), Path(c.path, i), c.score + pairs[p])
                    }
                }
                now = stay
            }
            for (c in now.values) (if (i + 1 < steps) waiting[i + 1] else done).offer(c.text, c.path, c.score)
        }
        val end = done.values.maxBy { it.score }
        val out = ArrayList<Token>()
        var text = end.text
        var path = end.path
        while (path != null) {
            out.add(Token(text.id, path.step))
            text = text.before!!
            path = path.before
        }
        return out.asReversed()
    }

    companion object {
        private val SECONDS = listOf(5, 10, 20)
        private const val WIDTH = 512
        private const val TAIL = 12800 // the last word comes only after some silence
        private const val MOST = 5 // pieces at one place
        private const val FOUR = 4 // rows of the joiner's second signature
        const val BEAM = 4 // candidate texts, as in the original library; 1 is the fastest
        const val LANGUAGE_MARK = 12
        private const val ENDS = ".?!。？！…।؟۔։።॥།᙮܀"
        private const val MARKS = ".,?!。、？！…"
        private val NO_SPACES = setOf("ja", "zh", "yue", "th", "lo", "my", "km")
    }
}
