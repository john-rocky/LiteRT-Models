package io.github.johnrocky.coverfirst

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.util.Log
import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.ocr.Box
import io.github.johnrocky.coverfirst.ocr.nowMs
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

private fun Box.json() = JSONObject().put("x0", x0).put("y0", y0).put("x1", x1).put("y1", y1)
private fun Span.json() = JSONObject().put("start", start).put("end", end).put("type", type)

private fun Analysis.json(file: File, image: Bitmap, bars: List<Box>) = JSONObject().apply {
    put("file", file.name)
    put("width", image.width)
    put("height", image.height)
    put("lines", JSONArray(lines.map { line ->
        JSONObject().put("text", line.text).put("box", line.box.json()).put("rotated", line.rotated)
            .put("places", JSONArray(line.places.map { JSONObject().put("x0", it.x0).put("x1", it.x1) }))
    }))
    put("text", text)
    put("ids", JSONArray(predictions.flatMap { it.encoding.ids.asList() }))
    put("labelIds", JSONArray(predictions.flatMap { it.labelIds.asList() }))
    put("parts", JSONArray(predictions.map {
        JSONObject().put("start", it.part.start).put("end", it.part.start + it.part.text.length)
            .put("count", it.encoding.ids.size)
    }))
    put("persons", JSONArray(persons.map { it.json() }))
    put("spans", JSONArray(spans.map { it.json() }))
    put("bars", JSONArray(bars.map { it.json() }))
    put("ms", JSONObject().put("reading", ms.reading).put("pii", ms.pii)
        .put("names", ms.names).put("rules", ms.rules).put("all", ms.all))
}

internal fun runPictures(
    inputs: File, runs: File, stopped: () -> Boolean, analyze: (Bitmap, Double) -> Analysis,
) {
    val time = System.currentTimeMillis().toString()
    val out = File(runs, time)
    check(out.mkdirs())
    val report = File(runs, "$time.json")
    val part = File(runs, "$time.part")
    val files = inputs.listFiles().orEmpty().filter { it.isFile && it.extension.equals("png", true) }
        .sortedBy { it.name }
    // Stream completed pictures so a long batch never retains all OCR results or bitmaps.
    part.bufferedWriter().use { writer ->
        writer.write("[")
        for ((i, file) in files.withIndex()) {
            if (stopped()) return
            val start = nowMs()
            val result = try {
                val image = decode(ImageDecoder.createSource(file))
                try {
                    val analysis = analyze(image, start)
                    val bars = analysis.selection.bars().map { it.box }
                    writePng(image, bars, File(out, file.name))
                    val record = analysis.json(file, image, bars)
                    Log.i("CoverFirst", "${file.name} ${bars.size} bars ${analysis.ms.all.toLong()} ms")
                    record
                } finally {
                    image.recycle()
                }
            } catch (e: Exception) {
                Log.e("CoverFirst", "${file.name} ${e.javaClass.simpleName}")
                JSONObject().put("file", file.name).put("error", e.javaClass.simpleName)
            }
            if (i > 0) writer.write(",")
            writer.write(result.toString())
        }
        writer.write("]")
    }
    check(part.renameTo(report))
}
