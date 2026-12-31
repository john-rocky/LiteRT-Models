package io.github.johnrocky.coverfirst

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BlendMode
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.PixelFormat
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.google.ai.edge.litert.Environment
import io.github.johnrocky.coverfirst.find.Persons
import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.gliner.GlinerExtractor
import io.github.johnrocky.coverfirst.ocr.*
import java.io.Closeable
import java.io.File
import java.util.concurrent.Executors

internal data class Timing(val reading: Double, val pii: Double, val names: Double, val rules: Double, val all: Double)

internal data class Analysis(
    val lines: List<ReadLine>, val text: String, val predictions: List<Prediction>,
    val persons: List<Span>, val spans: List<Span>, val selection: CoverSelection, val ms: Timing,
)

private fun Bitmap.region(b: Box): Raster {
    val pixels = IntArray(b.width * b.height)
    getPixels(pixels, 0, b.width, b.x0, b.y0, b.width, b.height)
    return Raster(b.width, b.height, pixels)
}

internal fun decode(source: ImageDecoder.Source): Bitmap = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
    // ImageDecoder honors orientation. Keep the original dimensions for both OCR and export.
    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
    // The reader, the screen and the shared picture all get the same opaque picture.
    decoder.setPostProcessor { canvas ->
        canvas.drawColor(Color.WHITE, BlendMode.DST_OVER)
        PixelFormat.OPAQUE
    }
}

/** A scroll capture that would stand on the screen too small to be checked. */
internal class TooLong : Exception()

internal fun writePng(image: Bitmap, bars: List<Box>, file: File) {
    // A fresh bitmap carries no EXIF, gain map or other attachments from the input.
    val output = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
    try {
        val row = IntArray(image.width)
        for (y in 0 until image.height) {
            image.getPixels(row, 0, row.size, 0, y, row.size, 1)
            paintBars(row, y, bars)
            output.setPixels(row, 0, row.size, 0, y, row.size, 1)
        }
        file.outputStream().buffered().use { check(output.compress(Bitmap.CompressFormat.PNG, 100, it)) }
    } finally {
        output.recycle()
    }
}

internal class CoverEngine private constructor(private val app: Context) : Closeable {
    private var users = 0
    private var prepared = false
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private val directory = File(app.filesDir, "models")
    private val shared = File(app.cacheDir, "shared")
    private val ocr = lazy { Engine.create(directory) }
    private val environment = lazy { Environment.create() }
    private val pii = lazy { PiiModel(directory, environment.value) }
    private val names = lazy { GlinerExtractor(app, directory, environment.value) }
    @Volatile private var closed = false

    private fun ui(block: () -> Unit) {
        main.post { if (!closed) block() }
    }

    private fun <T> submit(done: (Result<T>) -> Unit, work: () -> T) {
        worker.execute {
            if (closed) return@execute
            val result = runCatching(work)
            ui { done(result) }
        }
    }

    fun prepare(settingUp: () -> Unit, done: (Result<Unit>) -> Unit) = submit(done) {
        if (prepared) return@submit
        synchronized(installLock) {
            shared.listFiles()?.forEach { it.delete() }
            val specs = app.assets.open("model_sizes.txt").bufferedReader().useLines { lines ->
                lines.map { line ->
                    val (size, name) = line.split(' ')
                    // The labels have no published byte count. Use the validated bundled JSON.
                    val bytes = if (size != "0") size.toLong() else {
                        val data = app.assets.open("models/$name").use { it.readBytes() }
                        readLabels(data.toString(Charsets.UTF_8))
                        data.size.toLong()
                    }
                    PinnedFile(name, bytes, MODEL_FILES.values.find { it.file == name }?.sha256)
                }.toList()
            }
            if (specs.any { File(directory, it.file).length() != it.bytes }) ui(settingUp)
            unpackModels(directory, specs) { app.assets.open("models/$it") }
            prepared = true
        }
    }

    /** Loads the models while the person is still choosing a picture. */
    fun warm(done: (Result<Unit>) -> Unit) = submit(done) {
        analyze(Bitmap.createBitmap(DET_SIZE, DET_SIZE, Bitmap.Config.ARGB_8888), nowMs())
        pii.value.predict("Ada")
        names.value.extract("Ada")
    }

    fun open(uri: Uri, preview: (Bitmap, Bitmap) -> Unit, done: (Result<Analysis>) -> Unit) = submit(done) {
        val start = nowMs()
        val image = decode(ImageDecoder.createSource(app.contentResolver, uri))
        if (image.height > 3 * image.width || image.width > 3 * image.height) throw TooLong()
        // Very tall scroll captures can exceed GPU texture limits. Only shrink the preview.
        val scale = minOf(1.0, 4096.0 / maxOf(image.width, image.height))
        val display = if (scale == 1.0) image else Bitmap.createScaledBitmap(image,
            maxOf(1, (image.width * scale).toInt()), maxOf(1, (image.height * scale).toInt()), true)
        ui { preview(image, display) }
        analyze(image, start)
    }

    fun share(image: Bitmap, bars: List<Box>, done: (Result<File>) -> Unit) = submit(done) {
        check(shared.isDirectory || shared.mkdirs())
        File.createTempFile("covered-", ".png", shared).also { writePng(image, bars, it) }
    }

    fun runInputs(folder: File, done: (Result<Unit>) -> Unit) = submit(done) {
        runPictures(folder, File(folder.parentFile, "runs"), { closed }, ::analyze)
    }

    private fun analyze(image: Bitmap, start: Double): Analysis {
        val lines = readTiles(image.width, image.height) {
            check(!closed)
            ocr.value.read(image.region(it)).lines
        }
        val words = locateWords(lines, image.width, image.height, image::region)
        val text = lines.joinToString("\n") { it.text }
        val readAt = nowMs()
        check(!closed)
        val predictions = if (text.isBlank()) emptyList() else pii.value.predict(text)
        val piiAt = nowMs()
        check(!closed)
        val persons = if (text.isBlank()) emptyList() else {
            val model = names.value
            val parts = if (model.fits(text)) listOf(Part(0, text)) else splitText(text, model::fits)
            parts.flatMap { part ->
                check(!closed)
                model.extract(part.text, threshold = Persons.LOWEST).spans.mapNotNull { person(part, it) }
            }.let { Persons.pick(text, it) }
        }
        val namesAt = nowMs()
        val spans = predictions.flatMap { it.resolve(pii.value.labels, persons) }
        val selection = CoverSelection(words, spans)
        val end = nowMs()
        return Analysis(lines, text, predictions, persons, spans, selection,
            Timing(readAt - start, piiAt - readAt, namesAt - piiAt, end - namesAt, end - start))
    }

    override fun close() {
        closed = true
        main.removeCallbacksAndMessages(null)
        // Never tear down native buffers while an inference is still reading them.
        worker.execute {
            for (resource in listOf(names, pii, ocr, environment)) {
                if (resource.isInitialized()) runCatching { resource.value.close() }.onFailure {
                    Log.w("CoverFirst", "Failed to release model resource", it)
                }
            }
        }
        worker.shutdown()
    }

    /** To be called once by each screen that took the engine. */
    fun release() {
        if (--users > 0) return
        current = null
        close()
    }

    companion object {
        private val installLock = Any()
        private var current: CoverEngine? = null

        /** One set of models for the whole app, however many screens are open. Main thread only. */
        fun take(app: Context) = (current ?: CoverEngine(app).also { current = it }).also { it.users++ }
    }
}
