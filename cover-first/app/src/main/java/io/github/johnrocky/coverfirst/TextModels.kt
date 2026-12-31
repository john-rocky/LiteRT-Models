package io.github.johnrocky.coverfirst

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import io.github.johnrocky.coverfirst.find.Encoding
import io.github.johnrocky.coverfirst.find.Finder
import io.github.johnrocky.coverfirst.find.PiiTokenizer
import io.github.johnrocky.coverfirst.find.ScoredSpan
import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.gliner.GlinerDecoder
import org.json.JSONObject
import java.io.Closeable
import java.io.File

internal data class Part(val start: Int, val text: String)

// Keep line breaks inside a part. Only split within a line if the line itself
// overflows, and in that case never split a surrogate pair.
internal fun splitText(text: String, fits: (String) -> Boolean): List<Part> = buildList {
    val ends = text.indices.filter { text[it] == '\n' } + text.length
    var start = 0
    for (end in ends) {
        if (end <= start) continue
        if (fits(text.substring(start, end))) continue
        val lineStart = text.lastIndexOf('\n', end - 1) + 1
        if (lineStart > start) {
            add(Part(start, text.substring(start, lineStart - 1)))
            start = lineStart
        }
        while (start < end && !fits(text.substring(start, end))) {
            var lo = 0
            var hi = text.codePointCount(start, end)
            while (hi - lo > 1) {
                val mid = (lo + hi) / 2
                if (fits(text.substring(start, text.offsetByCodePoints(start, mid)))) lo = mid else hi = mid
            }
            check(lo > 0) { "Model cannot fit a single code point" }
            val cut = text.offsetByCodePoints(start, lo)
            add(Part(start, text.substring(start, cut)))
            start = cut
        }
    }
    if (start < text.length) add(Part(start, text.substring(start)))
}.filterNot { it.text.isBlank() }

internal fun person(part: Part, span: GlinerDecoder.Span): ScoredSpan? {
    if (span.label != "person") return null
    return ScoredSpan(
        part.start + part.text.offsetByCodePoints(0, span.start),
        part.start + part.text.offsetByCodePoints(0, span.end),
        span.confidence,
    )
}

internal fun readLabels(json: String): List<String> {
    val table = JSONObject(json).getJSONObject("id2label")
    require(table.length() == 161)
    return List(161) { table.getString(it.toString()) }
}

internal data class PiiInput(val ids: IntArray, val mask: IntArray) {
    val signature = "pii_${ids.size}"
}

internal fun padded(ids: IntArray): PiiInput {
    require(ids.size <= 512)
    val size = if (ids.size <= 128) 128 else 512
    return PiiInput(ids.copyOf(size), IntArray(size) { if (it < ids.size) 1 else 0 })
}

internal fun argmax(output: FloatArray, count: Int): IntArray = IntArray(count) { i ->
    val base = i * 161
    var best = 0
    for (id in 1 until 161) if (output[base + id] > output[base + best]) best = id
    best
}

internal data class Prediction(val part: Part, val encoding: Encoding, val labelIds: IntArray)

// The name model has its own windows. Rebase its spans into each PII part
// for Finder, then restore offsets in the single newline-joined document.
internal fun Part.localPersons(persons: List<Span>) = persons.mapNotNull {
    val a = maxOf(0, it.start - start)
    val b = minOf(text.length, it.end - start)
    if (a < b) Span(a, b, it.type) else null
}

internal fun Prediction.resolve(labels: List<String>, persons: List<Span>): List<Span> =
    Finder.cover(part.text, encoding, labelIds, labels, part.localPersons(persons)).map {
        Span(it.start + part.start, it.end + part.start, it.type)
    }

internal class PiiModel(private val directory: File, private val environment: Environment) : Closeable {
    private val vocab = File(directory, "pii_vocab.json").inputStream().use { PiiTokenizer(it) }
    val labels = readLabels(File(directory, "pii_labels.json").readText())
    private val compiled = lazy {
        val path = File(directory, "LFM2.5-Encoder-350M-PII-Detector_wi8fc.tflite")
        val options = CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
        }
        CompiledModel.create(path.absolutePath, options, environment)
    }

    fun predict(text: String): List<Prediction> {
        val all = vocab.encode(text)
        if (all.ids.size <= 512) return listOf(Prediction(Part(0, text), all, classify(all.ids)))
        return splitText(text) { vocab.encode(it).ids.size <= 480 }.map { part ->
            val encoding = vocab.encode(part.text)
            Prediction(part, encoding, classify(encoding.ids))
        }
    }

    private fun classify(ids: IntArray): IntArray {
        if (ids.isEmpty()) return IntArray(0)
        val input = padded(ids)
        val signature = input.signature
        val model = compiled.value
        // Both inputs are [1,S] int32. Bind by name so graph storage order cannot swap them.
        model.createInputBuffer("input_ids", signature).use { tokens ->
            model.createInputBuffer("attention_mask", signature).use { attention ->
                model.createOutputBuffer("output_0", signature).use { output ->
                    tokens.writeInt(input.ids)
                    attention.writeInt(input.mask)
                    model.run(
                        mapOf("input_ids" to tokens, "attention_mask" to attention),
                        mapOf("output_0" to output), signature,
                    )
                    val logits = output.readFloat()
                    check(logits.size == input.ids.size * 161)
                    return argmax(logits, ids.size)
                }
            }
        }
    }

    override fun close() {
        if (compiled.isInitialized()) compiled.value.close()
    }
}
