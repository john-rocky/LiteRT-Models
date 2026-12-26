package io.github.johnrocky.textfinder

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.text.Editable
import android.text.TextWatcher
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.GridView
import android.widget.ScrollView
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.view.WindowCompat
import io.github.johnrocky.textfinder.ocr.Engine
import io.github.johnrocky.textfinder.ocr.ReadLine
import io.github.johnrocky.textfinder.ocr.nowMs
import io.github.johnrocky.textfinder.ocr.unpackModels
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.ceil

class MainActivity : ComponentActivity() {
    private lateinit var choose: Button
    private lateinit var status: TextView
    private lateinit var results: LinearLayout
    private lateinit var search: EditText
    private lateinit var pileFrame: View
    private lateinit var grid: GridView
    private lateinit var noMatch: TextView
    private lateinit var card: View
    private lateinit var cardTitle: TextView
    private lateinit var cardTime: TextView
    private lateinit var backToPile: Button
    private lateinit var detailScroll: ScrollView
    private lateinit var gridAdapter: PileAdapter
    private val worker = Executors.newSingleThreadExecutor()
    private val previewWorker = Executors.newSingleThreadExecutor()
    private val handler = Handler(Looper.getMainLooper())
    private var pile = emptyList<PileEntry>()
    private var visibleEntries = emptyList<PileEntry>()
    private var totalReadMs = 0.0
    // Wall-clock time from the first read to the latest one: the time a person waits, shown on screen.
    // totalReadMs (the sum of per-photo reads) leaves out decoding thumbnails and drawing, so it is shorter.
    @Volatile private var wallStartMs = 0.0
    private var wallMs = 0.0
    private var processed = 0
    private var readCount = 0
    private var singleResult: PileEntry? = null
    private var singlePreview: Bitmap? = null
    private var detailEntry: PileEntry? = null
    private var detailQuery = ""
    private var detailBitmap: Bitmap? = null
    private var detailImage: PhotoView? = null
    private var firstMatchingLine: View? = null
    private var detailGeneration = 0
    private val backCallback = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = closeDetail()
    }

    private data class RunRequest(val mode: String, val query: String)

    // Engine and its native buffers are only accessed on the worker.
    private var engine: Engine? = null
    private var ready = false
    private var busy = true
    private var typing = false // the keyboard is open
    private var pendingRun: RunRequest? = null

    private val picker = registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia()) { uris ->
        if (uris.isNotEmpty() && ready && !busy) readPicked(uris)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)
        choose = findViewById(R.id.choose_photos)
        status = findViewById(R.id.status)
        results = findViewById(R.id.results)
        search = findViewById(R.id.search)
        pileFrame = findViewById(R.id.pile_frame)
        grid = findViewById(R.id.grid)
        noMatch = findViewById(R.id.no_match)
        card = findViewById(R.id.result_card)
        cardTitle = findViewById(R.id.card_title)
        cardTime = findViewById(R.id.card_time)
        backToPile = findViewById(R.id.back_to_pile)
        detailScroll = findViewById(R.id.detail_scroll)
        gridAdapter = PileAdapter()
        grid.adapter = gridAdapter
        grid.setOnItemClickListener { _, _, position, _ -> openDetail(visibleEntries[position]) }
        search.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                updateSearch()
                grid.setSelection(0)
            }
        })
        backToPile.setOnClickListener { closeDetail() }
        onBackPressedDispatcher.addCallback(this, backCallback)

        // targetSdk 35 draws edge-to-edge on Android 15. Keep controls inside the system bars.
        val root = findViewById<LinearLayout>(R.id.root)
        val pad = root.paddingLeft
        root.setOnApplyWindowInsetsListener { view, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
            view.setPadding(pad + bars.left, pad + bars.top, pad + bars.right, pad + bars.bottom)
            if (typing != insets.isVisible(WindowInsets.Type.ime())) {
                typing = !typing
                updateCard()
                updateChoose()
            }
            insets
        }
        root.requestApplyInsets()

        choose.setOnClickListener {
            picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        if (savedInstanceState == null) pendingRun = runRequest(intent)
        if (pendingRun != null) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        worker.execute {
            try {
                val models = File(filesDir, "models")
                unpackModels(models) { assets.open("models/$it") }
                engine = Engine.create(models)
                ui {
                    ready = true
                    finishWork(getString(R.string.ready))
                }
            } catch (e: Throwable) {
                val message = message(e)
                Log.e(TAG, "Model initialization failed: $message", e)
                ui {
                    ready = false
                    pendingRun = null
                    finishWork(message)
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val request = runRequest(intent) ?: return
        if (ready && !busy) startRequestedRun(request)
        else if (busy) pendingRun = request
    }

    private fun runRequest(intent: Intent): RunRequest? {
        val mode = intent.getStringExtra("run") ?: return null
        return if (mode == "dir:inputs" || mode == "pile:inputs") {
            RunRequest(mode, intent.getStringExtra("query").orEmpty())
        } else null
    }

    private fun startRequestedRun(request: RunRequest) {
        if (request.mode == "dir:inputs") startRun()
        else {
            val entries = inputFiles().map { file -> PileEntry(file.name, { file.inputStream() }) }
            startPile(entries, request.query)
        }
    }

    private fun inputFiles(): List<File> = File(filesDir, "inputs").listFiles()?.filter {
        it.isFile && it.extension.lowercase() in setOf("png", "jpg")
    }?.sortedBy { it.name }.orEmpty()

    private fun ui(action: () -> Unit) {
        runOnUiThread {
            if (!isDestroyed && !isFinishing) action()
        }
    }

    /** The button is there only when it can be used: not during a read, not over an open photo. */
    private fun updateChoose() {
        choose.visibility = if (ready && !busy && !typing && detailEntry == null) View.VISIBLE else View.GONE
    }

    private fun beginWork() {
        busy = true
        updateChoose()
        results.removeAllViews()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun finishWork(message: String) {
        status.text = message
        busy = false
        updateChoose()
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (ready) pendingRun?.let { request ->
            pendingRun = null
            startRequestedRun(request)
        }
    }

    private fun displayName(uri: Uri): String {
        return contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0) else null
        } ?: uri.lastPathSegment ?: "Photo"
    }

    private fun readPicked(uris: List<Uri>) {
        val entries = uris.mapIndexed { index, uri ->
            PileEntry("Photo ${index + 1}", {
                contentResolver.openInputStream(uri) ?: error("Unreadable image.")
            }, { displayName(uri) })
        }
        startPile(entries, null)
    }

    private fun startPile(entries: List<PileEntry>, scriptedQuery: String?) {
        beginWork()
        closeDetail()
        pile = entries
        processed = 0
        readCount = 0
        totalReadMs = 0.0
        wallMs = 0.0
        search.isEnabled = false
        search.setText("")
        updatePileProgress()
        updateSearch()
        grid.setSelection(0)
        val started = System.currentTimeMillis()
        worker.execute {
            try {
                readPile(entries, scriptedQuery, started)
            } catch (e: Throwable) {
                Log.e(TAG, "Pile read failed", e)
                ui { finishWork(getString(R.string.run_failed, message(e))) }
            }
        }
    }

    private fun readPile(entries: List<PileEntry>, scriptedQuery: String?, started: Long) {
        // Populate dim thumbnails in selection order before the first OCR read.
        val names = entries.map { entry ->
            if (isDestroyed) return
            val name = runCatching { entry.resolveName?.invoke() ?: entry.name }.getOrDefault(entry.name)
            val thumbnail = runCatching { loadPreview(entry.open, THUMBNAIL_LIMIT) }.getOrNull()
            ui {
                entry.name = name
                entry.thumbnail = thumbnail
                updateSearch()
                if (detailEntry === entry) renderDetail(entry)
            }
            name
        }
        val fileResults = JSONArray()
        wallStartMs = nowMs()
        for ((index, entry) in entries.withIndex()) {
            if (isDestroyed) return
            val name = names[index]
            val start = nowMs()
            val result: PhotoRead
            try {
                val full = readPhoto(checkNotNull(engine)) { entry.open().use { it.readBytes() } }
                result = full.copy(preview = boundedPreview(full.preview, THUMBNAIL_LIMIT))
            } catch (e: Throwable) {
                val error = message(e)
                val elapsed = nowMs() - start
                if (scriptedQuery != null) {
                    fileResults.put(JSONObject().put("file", name).put("error", error).put("ms", elapsed))
                }
                Log.e(TAG, "$name: ${elapsed.toLong()}ms error=${error.replace('\n', ' ')}")
                ui {
                    entry.error = error
                    onPileRead(entry, elapsed)
                }
                continue
            }
            if (scriptedQuery != null) {
                fileResults.put(readJson(1, result).put("file", name).put("ms", result.wholeMs))
            }
            Log.i(TAG, "$name: ${result.wholeMs.toLong()}ms/${result.page.lines.size} lines")
            ui {
                entry.photo = result
                entry.thumbnail = result.preview
                readCount++
                search.isEnabled = true
                onPileRead(entry, result.wholeMs)
            }
        }
        ui {
            updatePileProgress()
            if (scriptedQuery == null) finishWork(status.text.toString())
            else typeRunQuery(scriptedQuery, started, fileResults)
        }
    }

    private fun onPileRead(entry: PileEntry, elapsed: Double) {
        processed++
        totalReadMs += elapsed
        wallMs = nowMs() - wallStartMs
        updatePileProgress()
        updateSearch()
        if (detailEntry === entry) renderDetail(entry)
    }

    private fun updatePileProgress() {
        val progress = if (processed < pile.size) {
            getString(R.string.pile_reading, processed, pile.size, wallMs / 1000)
        } else getString(R.string.pile_complete, readCount, wallMs / 1000)
        val failures = processed - readCount
        status.text = if (failures > 0) getString(R.string.pile_errors, progress, failures) else progress
    }

    private fun matchingEntries(query: String): List<PileEntry> = if (query.isEmpty()) pile else pile.filter { entry ->
        entry.photo?.let { matchesPhoto(it.page.lines.map(ReadLine::text), query) } == true
    }

    private fun updateSearch() {
        val query = search.text.toString()
        visibleEntries = matchingEntries(query)
        gridAdapter.notifyDataSetChanged()
        noMatch.visibility = if (query.isNotEmpty() && visibleEntries.isEmpty()) View.VISIBLE else View.GONE
        // The fewer photos are left, the larger they are; the only one left fills the width.
        grid.numColumns = when {
            query.isEmpty() || visibleEntries.size > 4 -> 3
            visibleEntries.size > 1 -> 2
            else -> 1
        }
        val result = if (query.isNotEmpty()) visibleEntries.singleOrNull() else null
        if (result !== singleResult) {
            singleResult = result
            singlePreview = null
            if (result != null) previewWorker.execute {
                val bitmap = runCatching { loadPreview(result.open, PREVIEW_LIMIT) }.getOrNull() ?: return@execute
                ui {
                    if (singleResult === result) {
                        singlePreview = bitmap
                        gridAdapter.notifyDataSetChanged()
                    } else bitmap.recycle()
                }
            }
        }
        updateCard()
    }

    private fun updateCard() {
        // The keyboard takes half of the screen: the card would lie over the line that was found.
        val show = singleResult != null && !typing
        card.visibility = if (show) View.VISIBLE else View.GONE
        grid.setPadding(0, 0, 0, if (show) dp(190) else 0)
        if (!show) return
        cardTitle.text = getString(R.string.found_one, pile.size)
        cardTime.text = getString(R.string.pile_read_time, wallMs / 1000)
    }

    private inner class PileAdapter : BaseAdapter() {
        override fun getCount() = visibleEntries.size
        override fun getItem(position: Int) = visibleEntries[position]
        override fun getItemId(position: Int) = position.toLong()

        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val entry = getItem(position)
            val photo = entry.photo
            val thumbnail = if (entry === singleResult) singlePreview ?: entry.thumbnail else entry.thumbnail
            val tile = convertView as? PhotoView ?: PhotoView(this@MainActivity, square = true)
            tile.bind(thumbnail, photo?.width ?: thumbnail?.width ?: 1, photo?.height ?: thumbnail?.height ?: 1,
                photo?.page?.lines.orEmpty(), search.text.toString(), photo == null)
            tile.contentDescription = when {
                photo != null -> getString(R.string.tile_read, entry.name, photo.page.lines.size)
                entry.error != null -> getString(R.string.tile_failed, entry.name)
                else -> getString(R.string.tile_pending, entry.name)
            }
            return tile
        }
    }

    private fun openDetail(entry: PileEntry) {
        detailEntry = entry
        detailQuery = search.text.toString()
        detailBitmap = null
        val generation = ++detailGeneration
        getSystemService(InputMethodManager::class.java)?.hideSoftInputFromWindow(search.windowToken, 0)
        search.clearFocus()
        updateChoose()
        status.visibility = View.GONE
        search.visibility = View.GONE
        pileFrame.visibility = View.GONE
        detailScroll.visibility = View.VISIBLE
        backToPile.visibility = View.VISIBLE
        backCallback.isEnabled = true
        renderDetail(entry)
        detailScroll.scrollTo(0, 0)
        previewWorker.execute {
            val bitmap = runCatching { loadPreview(entry.open, PREVIEW_LIMIT) }.getOrNull()
            if (bitmap != null) ui {
                if (detailGeneration == generation) {
                    detailBitmap = bitmap
                    if (entry.photo == null) renderDetail(entry) else detailImage?.setPreview(bitmap)
                } else bitmap.recycle()
            }
        }
    }

    private fun renderDetail(entry: PileEntry) {
        results.removeAllViews()
        firstMatchingLine = null
        val photo = entry.photo
        val bitmap = detailBitmap ?: entry.thumbnail
        val image = if (photo != null) PhotoView(this, photo, detailQuery) else PhotoView(this).apply {
            bind(bitmap, bitmap?.width ?: 1, bitmap?.height ?: 1, emptyList(), "", false)
        }
        detailBitmap?.let(image::setPreview)
        detailImage = image
        results.addView(image, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
        ))
        if (photo == null) {
            addText(entry.error ?: getString(R.string.tile_pending, entry.name))
            return
        }
        photo.notice?.let { addText(it, 14f) }
        if (photo.page.lines.isEmpty()) addText(getString(R.string.no_text))
        val (matching, other) = photo.page.lines.partition { detailQuery.isNotEmpty() && matchesLine(it.text, detailQuery) }
        for (line in matching) {
            val row = addLine(line, true)
            if (firstMatchingLine == null) firstMatchingLine = row
        }
        for (line in other) addLine(line, false)
    }

    private fun closeDetail() {
        detailGeneration++
        detailEntry = null
        detailBitmap = null
        detailImage = null
        firstMatchingLine = null
        backCallback.isEnabled = false
        backToPile.visibility = View.GONE
        detailScroll.visibility = View.GONE
        results.removeAllViews()
        updateChoose()
        status.visibility = View.VISIBLE
        search.visibility = View.VISIBLE
        pileFrame.visibility = View.VISIBLE
    }

    private fun typeRunQuery(query: String, started: Long, files: JSONArray) {
        closeDetail()
        search.setText("")
        fun typeNext(end: Int) {
            if (end < query.length) {
                handler.postDelayed({
                    val next = Character.offsetByCodePoints(query, end, 1)
                    search.setText(query.substring(0, next))
                    search.setSelection(next)
                    typeNext(next)
                }, 250)
            } else {
                handler.postDelayed({
                    search.setText(query)
                    val matches = matchingEntries(query)
                    val matchingFiles = matches.map { it.name }
                    Log.i(TAG, "Search '$query': ${matchingFiles.joinToString(", ").ifEmpty { "no matches" }}")
                    val report = JSONObject().put("startedAtMs", started).put("files", files)
                        .put("totalReadMs", totalReadMs).put("wallReadMs", wallMs).put("query", query).put("matchingFiles", JSONArray(matchingFiles))
                    val match = matches.singleOrNull()
                    if (match != null) {
                        // Leave the result card on screen for its full 3 s before opening the photo.
                        handler.postDelayed({
                            openDetail(match)
                            handler.postDelayed({
                                firstMatchingLine?.let { line ->
                                    line.requestRectangleOnScreen(Rect(0, 0, line.width, line.height), true)
                                    line.performClick()
                                }
                                savePileRun(started, report)
                            }, 1000)
                        }, 3000)
                    } else savePileRun(started, report)
                }, 1500)
            }
        }
        typeNext(0)
    }

    private fun savePileRun(started: Long, report: JSONObject) {
        worker.execute {
            try {
                val runDir = File(filesDir, "runs")
                check(runDir.isDirectory || runDir.mkdirs()) { "Could not create runs directory." }
                val target = File(runDir, "$started-pile.json")
                val temp = File(runDir, "$started-pile.json.tmp")
                temp.writeText(report.toString(2), Charsets.UTF_8)
                check(temp.renameTo(target)) { "Could not save ${target.name}." }
                ui { finishWork(status.text.toString()) }
            } catch (e: Throwable) {
                Log.e(TAG, "Pile run failed", e)
                ui {
                    Toast.makeText(this, getString(R.string.run_failed, message(e)), Toast.LENGTH_LONG).show()
                    finishWork(status.text.toString())
                }
            }
        }
    }

    private fun startRun() {
        beginWork()
        closeDetail()
        pile = emptyList()
        search.setText("")
        search.visibility = View.GONE
        pileFrame.visibility = View.GONE
        detailScroll.visibility = View.VISIBLE
        worker.execute {
            try {
                val files = inputFiles()
                val fileResults = JSONArray()
                val started = System.currentTimeMillis()
                for (file in files) {
                    if (isDestroyed) return@execute
                    val reads = JSONArray()
                    val summaries = mutableListOf<String>()
                    for (i in 1..3) {
                        ui { status.text = getString(R.string.reading, "${file.name} ($i/3)") }
                        try {
                            val photo = readPhoto(checkNotNull(engine)) { file.readBytes() }
                            reads.put(readJson(i, photo))
                            summaries.add("${photo.wholeMs.toLong()}ms/${photo.page.lines.size} lines")
                            if (i == 3) ui { showPhoto(file.name, photo) }
                            else photo.preview.recycle()
                        } catch (e: Throwable) {
                            val error = message(e)
                            reads.put(JSONObject().put("read", i).put("error", error))
                            summaries.add("error=$error")
                            if (i == 3) ui { showError(file.name, error) }
                        }
                    }
                    fileResults.put(JSONObject().put("file", file.name).put("reads", reads))
                    // One summary log entry per file, with all three attempts.
                    Log.i(TAG, "${file.name}: ${summaries.joinToString(" | ").replace('\n', ' ')}")
                }
                val report = JSONObject().put("startedAtMs", started).put("files", fileResults)
                val runDir = File(filesDir, "runs")
                check(runDir.isDirectory || runDir.mkdirs()) { "Could not create runs directory." }
                val target = File(runDir, "$started.json")
                val temp = File(runDir, "$started.json.tmp")
                temp.writeText(report.toString(2), Charsets.UTF_8)
                check(temp.renameTo(target)) { "Could not save ${target.name}." }
                ui {
                    if (files.isEmpty()) addText(getString(R.string.empty_inputs))
                    finishWork(getString(R.string.run_saved, target.name))
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Run failed", e)
                ui { finishWork(getString(R.string.run_failed, message(e))) }
            }
        }
    }

    private fun readJson(index: Int, photo: PhotoRead): JSONObject {
        val lines = JSONArray()
        for (line in photo.page.lines) {
            val box = line.box
            lines.put(JSONObject()
                .put("text", line.text + "\n")
                .put("confidence", line.confidence)
                .put("box", JSONObject().put("x0", box.x0).put("y0", box.y0).put("x1", box.x1).put("y1", box.y1)))
        }
        return JSONObject()
            .put("read", index)
            .put("text", photo.page.text)
            .put("lines", lines)
            .put("detMs", photo.page.detMs)
            .put("recMs", photo.page.recMs)
            .put("wholeMs", photo.wholeMs)
            .apply { photo.notice?.let { put("notice", it) } }
    }

    private fun addText(text: String, size: Float = 16f): TextView {
        return TextView(this).apply {
            this.text = text
            textSize = size
            setPadding(0, dp(6), 0, dp(6))
            results.addView(this, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
            ))
        }
    }

    private fun showPhoto(name: String, photo: PhotoRead) {
        addText(name, 18f)
        results.addView(PhotoView(this, photo), LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
        ))
        addText(getString(R.string.read_time, photo.wholeMs), 12f)
        photo.notice?.let { addText(it, 14f) }
        if (photo.page.lines.isEmpty()) addText(getString(R.string.no_text))
        for (line in photo.page.lines) addLine(line, false)
    }

    /** One read line with its Copy button; the whole row can be tapped. */
    private fun addLine(line: ReadLine, highlighted: Boolean): View {
        val words = TextView(this).apply {
            text = line.text
            textSize = if (highlighted) 20f else 18f
            if (highlighted) typeface = Typeface.DEFAULT_BOLD
            setTextColor(getColor(R.color.ink))
        }
        val copy = TextView(this).apply {
            text = getString(R.string.copy)
            textSize = 17f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(getColor(R.color.accent))
            setPadding(dp(12), 0, 0, 0)
            gravity = Gravity.END
            // as wide as the longer word from the start, so the line does not move when it is copied
            minWidth = dp(12) + ceil(paint.measureText(getString(R.string.copied))).toInt()
        }
        val row = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(56)
            setBackgroundResource(if (highlighted) R.drawable.row_found else R.drawable.row)
            setPadding(dp(16), dp(10), dp(16), dp(10))
            isFocusable = true
            addView(words, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(copy)
        }
        row.setOnClickListener {
            checkNotNull(getSystemService(ClipboardManager::class.java)).setPrimaryClip(
                ClipData.newPlainText(getString(R.string.app_name), line.text),
            )
            copy.text = getString(R.string.copied)
            // Android 13 and newer confirm a copy by themselves.
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) Toast.makeText(this, R.string.copied, Toast.LENGTH_SHORT).show()
        }
        results.addView(row, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(8) })
        return row
    }

    private fun showError(name: String, error: String) {
        addText(getString(R.string.reading_failed, name, error))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density + 0.5f).toInt()
    private fun message(e: Throwable): String = e.message ?: e.javaClass.simpleName

    override fun onDestroy() {
        handler.removeCallbacksAndMessages(null)
        previewWorker.shutdownNow()
        // Queue disposal after any active native operation completes.
        worker.execute {
            engine?.close()
            engine = null
        }
        worker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "TextFinder"
        private const val THUMBNAIL_LIMIT = 420
        private const val PREVIEW_LIMIT = 1200
    }
}
