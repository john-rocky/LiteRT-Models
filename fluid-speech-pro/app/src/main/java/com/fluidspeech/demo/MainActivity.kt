package com.fluidspeech.demo

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.text.Editable
import android.text.SpannableString
import android.text.TextWatcher
import android.text.style.BackgroundColorSpan
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.WindowInsets
import android.widget.*
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val executor = Executors.newSingleThreadExecutor()
    private lateinit var models: Models
    private lateinit var pick: Button
    private lateinit var backend: Spinner
    private lateinit var status: TextView
    private lateinit var transcript: TextView
    private lateinit var scroll: ScrollView
    private lateinit var search: EditText
    private lateinit var results: ListView
    private lateinit var selection: TextView
    private var body = ""
    private var words: List<Word> = emptyList()
    private var hits: List<Word> = emptyList()
    private var requestedScroll = false
    private var busy = false
    private val tag = "FluidSpeech"

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        models = Models(this)
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(251, 250, 247))
            setOnApplyWindowInsetsListener { v, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(bars.left + dp(18), bars.top + dp(14), bars.right + dp(18), bars.bottom + dp(8))
                insets
            }
        }
        fun label(size: Float) = TextView(this).apply { textSize = size; setTextColor(Color.rgb(31, 45, 44)) }
        page.addView(label(26f).apply { text = getString(R.string.app_name); setTypeface(typeface, Typeface.BOLD) })
        val toolbar = LinearLayout(this)
        pick = Button(this).apply {
            text = "Choose audio"
            setOnClickListener { startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*"), 1) }
        }
        toolbar.addView(pick)
        backend = Spinner(this).apply {
            contentDescription = "Transcription backend"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item,
                listOf("Auto") + models.available.map { it.uppercase(Locale.ROOT) })
        }
        toolbar.addView(backend)
        page.addView(toolbar)
        status = label(14f)
        page.addView(status)
        search = EditText(this).apply { hint = "Find a word"; setSingleLine(true); textSize = 17f }
        page.addView(search)
        results = ListView(this)
        page.addView(results, LinearLayout.LayoutParams(-1, dp(108)))
        selection = label(14f)
        page.addView(selection)
        scroll = ScrollView(this)
        transcript = label(19f).apply { setLineSpacing(dp(4).toFloat(), 1f) }
        scroll.addView(transcript)
        page.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(page)
        page.isFocusableInTouchMode = true
        page.requestFocus()
        search.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) { render() }
            override fun afterTextChanged(e: Editable?) {}
        })
        results.setOnItemClickListener { _, _, position, _ -> scrollToHit(hits[position]) }
        transcript.setOnTouchListener { view, event ->
            if (event.action == MotionEvent.ACTION_UP) {
                val offset = transcript.getOffsetForPosition(event.x, event.y)
                words.firstOrNull { offset in it.start until it.end }?.let { showTime(it) }
                view.performClick()
            }
            true
        }
        if (!handleIntent(intent)) {
            restoreTranscript()
            prepareFirstLaunch()
        }
        render()
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density + 0.5).toInt()

    private fun prepareFirstLaunch() {
        executor.execute {
            try {
                models.prepare(models.available.first()) { update(it) }
                runOnUiThread { if (!busy && body.isEmpty()) status.text = "Ready" }
            } catch (e: Exception) { update(e.message ?: "Download failed") }
        }
    }

    private fun update(message: String) = runOnUiThread { if (!isDestroyed) status.text = message }
    private fun formatTime(seconds: Double): String {
        val millis = (seconds * 1000).toLong()
        return String.format(Locale.ROOT, "%d:%02d:%02d.%03d", millis / 3600000,
            millis / 60000 % 60, millis / 1000 % 60, millis % 1000)
    }

    private fun showTime(word: Word) {
        selection.text = "${body.substring(word.start, word.end)}  ·  ${formatTime(word.seconds)}"
    }

    private fun scrollToHit(word: Word) {
        showTime(word)
        transcript.post {
            transcript.layout?.let { layout ->
                scroll.scrollTo(0, layout.getLineTop(layout.getLineForOffset(word.start)))
                Log.i(tag, "hit offset=${word.start} sample=${word.sample}")
            }
        }
    }

    private fun render() {
        hits = findHits(body, words, search.text.toString())
        val marked = SpannableString(body)
        for (w in hits) marked.setSpan(BackgroundColorSpan(Color.rgb(253, 220, 134)), w.start, w.end, 0)
        transcript.text = marked
        results.visibility = if (hits.isEmpty()) View.GONE else View.VISIBLE
        results.adapter = ArrayAdapter(this, android.R.layout.simple_list_item_1, hits.map {
            "${formatTime(it.seconds)}   ${body.substring(it.start, it.end)}"
        })
        selection.text = when {
            search.text.isNullOrBlank() -> if (words.isEmpty()) "" else "Tap a word for its time"
            hits.isEmpty() -> "No matches"
            else -> "${hits.size} matches"
        }
        if (requestedScroll && hits.isNotEmpty()) {
            requestedScroll = false
            scrollToHit(hits.first())
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent): Boolean {
        val path = intent.getStringExtra("input")
        if (path != null && intent.getBooleanExtra("autostart", false)) {
            val src = if (File(path).isAbsolute) File(path) else File(filesDir, path)
            val file = src.canonicalFile
            if (!file.toPath().startsWith(filesDir.canonicalFile.toPath()) || !file.isFile) {
                update("Input must be a file in the app’s files directory")
                return true
            }
            start(Uri.fromFile(file), intent.getStringExtra("backend") ?: "auto",
                file.name, intent.getStringExtra("take") ?: "")
        }
        val query = intent.getStringExtra("query")
        if (query != null) {
            if (body.isEmpty() && !busy) restoreTranscript()
            requestedScroll = true
            search.setText(query)
            return true
        }
        return path != null
    }

    @Deprecated("Used with the framework document picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 1 && resultCode == RESULT_OK) data?.data?.let {
            start(it, backend.selectedItem.toString().lowercase(Locale.ROOT), it.lastPathSegment ?: "audio", "")
        }
    }

    private fun restoreTranscript() {
        val record = File(filesDir, "take.json")
        if (!record.exists()) return
        try {
            val data = JSONObject(record.readText())
            body = data.getString("transcript")
            val list = data.getJSONArray("word_offsets_utf16_and_sample")
            words = (0 until list.length()).map { i ->
                val w = list.getJSONArray(i)
                Word(w.getInt(0), w.getInt(1), w.getLong(2))
            }
            status.text = data.getString("status")
        } catch (e: Exception) { update(e.message ?: "Could not read previous take") }
    }

    private fun start(uri: Uri, requested: String, name: String, take: String) {
        if (busy) { update("A transcription is already running"); return }
        if (requested != "auto" && requested !in models.available) {
            update("Backend unavailable on this device")
            return
        }
        busy = true
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        pick.isEnabled = false
        backend.isEnabled = false
        body = ""
        words = emptyList()
        render()
        executor.execute {
            try {
                val order = if (requested == "auto") models.available else listOf(requested)
                for (accel in order) {
                    try {
                        models.prepare(accel) { update(it) }
                        update("Opening ${accel.uppercase(Locale.ROOT)} encoder")
                        openAudio(this, uri).use { input ->
                            val text = Transcript(File(models.directory, "tokenizer.json"))
                            val job = Transcription(input, text) { running ->
                                check(!Thread.currentThread().isInterrupted) { "Transcription interrupted" }
                                val snapshot = text.text
                                val index = text.words.toList()
                                val timing = running.status()
                                runOnUiThread {
                                    if (!isDestroyed) { body = snapshot; words = index; status.text = timing; render() }
                                }
                            }
                            job.run(models.directory, applicationInfo.nativeLibraryDir, accel)
                            val record = job.record().put("input", name).put("take", take)
                                .put("transcript", text.text).put("status", job.status())
                            writeResult("transcript.txt", text.text)
                            writeResult("take.json", record.toString())
                            logChunks("transcript", text.text)
                            logChunks("record", record.toString())
                            Log.i(tag, "done backend=$accel tokens=${job.tokens.length()} take=$take")
                            update(job.status())
                        }
                        break
                    } catch (e: Exception) {
                        if (accel == order.last() || Thread.currentThread().isInterrupted) throw e
                        Log.i(tag, "$accel unavailable: ${e.message}")
                    }
                }
            } catch (e: Exception) {
                Log.e(tag, "failed take=$take", e)
                update(e.message ?: "Transcription failed")
            } finally {
                runOnUiThread {
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    busy = false
                    pick.isEnabled = true
                    backend.isEnabled = true
                }
            }
        }
    }

    private fun writeResult(name: String, value: String) {
        val tmp = File(filesDir, "$name.tmp")
        tmp.writeText(value)
        check(tmp.renameTo(File(filesDir, name))) { "Unable to save $name" }
    }

    private fun logChunks(kind: String, value: String) {
        value.chunked(900).forEachIndexed { i, part -> Log.i(tag, "$kind[$i] $part") }
    }

    override fun onDestroy() { executor.shutdownNow(); super.onDestroy() }
}
