package com.johnrocky.documentsearch

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.database.SQLException
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.text.InputFilter
import android.text.InputType
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.*
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

// Bound pasted text before SQLite row storage or allocating the BPE merge queue.
private const val MAX_ENTRY_LENGTH = 65_536
private const val SPLIT_ENTRY = "Text is too long. Split it into shorter entries (up to 128 tokens each)."

class MainActivity : Activity() {
    private lateinit var root: LinearLayout
    private lateinit var content: LinearLayout
    private lateinit var field: EditText
    private lateinit var action: Button
    private lateinit var tab: Button
    private lateinit var status: TextView
    private lateinit var store: DocumentStore
    private lateinit var files: ModelFiles
    private val worker = Executors.newSingleThreadExecutor()
    internal var engine: TextEncoder? = null
    private var editing = false
    private var busy = false
    private var record: String? = null
    private var scroll: ScrollView? = null
    private var latest: SearchResult? = null
    private var draft = ""
    private var notice = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Android 8.0 supports dark navigation icons through the view flag. The theme attribute arrived in 8.1.
        if (Build.VERSION.SDK_INT == Build.VERSION_CODES.O) {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = window.decorView.systemUiVisibility or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        }
        store = DocumentStore(applicationContext)
        files = ModelFiles(File(filesDir, "models"))
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.WHITE)
            isFocusableInTouchMode = true
            // Keep keyboard focus on the container without painting a full-screen focus highlight.
            defaultFocusHighlightEnabled = false
            setOnApplyWindowInsetsListener { v, insets ->
                @Suppress("DEPRECATION")
                v.setPadding(dp(18) + insets.systemWindowInsetLeft, dp(12) + insets.systemWindowInsetTop,
                    dp(18) + insets.systemWindowInsetRight, dp(10) + insets.systemWindowInsetBottom)
                insets
            }
        }
        setContentView(root)
        draft = savedInstanceState?.getString("draft").orEmpty()
        showPage(false)
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
    private fun label(value: String, size: Int = 16, bold: Boolean = false) = TextView(this).apply {
        text = value
        textSize = size.toFloat()
        setTextColor(Color.rgb(31, 46, 50))
        if (bold) setTypeface(typeface, Typeface.BOLD)
        setPadding(0, dp(5), 0, dp(5))
    }
    private fun button(value: String, tap: () -> Unit) = Button(this).apply {
        text = value
        isAllCaps = false
        setOnClickListener { tap() }
    }

    private fun showPage(documents: Boolean) {
        if (!editing && ::field.isInitialized) draft = field.text.toString()
        notice = ""
        editing = documents
        root.removeAllViews()
        val nav = LinearLayout(this)
        nav.addView(label(if (editing) "Saved documents" else "Document search", 23, true),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        tab = button(if (editing) "Search" else "Documents") { showPage(!editing) }
        nav.addView(tab)
        root.addView(nav)
        status = label("", 14)
        if (editing) {
            root.addView(button("Add document") { editor(null) })
        } else {
            field = EditText(this).apply {
                hint = "Ask about your documents"
                contentDescription = "Question"
                setSingleLine(true)
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
                // Retain an overflow marker even at a surrogate boundary so submit can explain a large paste.
                filters = arrayOf(InputFilter.LengthFilter(MAX_ENTRY_LENGTH + 2))
                imeOptions = EditorInfo.IME_ACTION_SEARCH
                setText(draft)
                setOnEditorActionListener { _, id, _ ->
                    if (id == EditorInfo.IME_ACTION_SEARCH) { action.performClick(); true } else false
                }
            }
            root.addView(field)
            action = button("Search") { submit() }
            root.addView(action)
        }
        root.addView(status)
        content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).also { it.addView(content); root.addView(it) }
        if (editing) renderDocuments() else latest?.let { display(it) }
        refresh()
    }

    private fun renderDocuments() {
        content.removeAllViews()
        val rows = try {
            store.all()
        } catch (e: SQLException) {
            showNotice("Could not read saved documents: ${e.message.orEmpty()}")
            return
        }
        content.addView(label("${rows.size} saved documents", 16, true))
        if (rows.isEmpty()) content.addView(label("No saved documents. Tap Add document to begin."))
        rows.forEach { saved ->
            content.addView(label(saved.doc.text).apply {
                setPadding(dp(4), dp(16), dp(4), dp(16))
                setOnClickListener { editor(saved.doc) }
                contentDescription = "Edit document: ${saved.doc.text}"
            })
        }
    }

    private fun editor(doc: Document?) {
        val input = EditText(this).apply {
            hint = "Type or paste a document"
            minLines = 3
            maxLines = 10
            setText(doc?.text.orEmpty())
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            filters = arrayOf(InputFilter.LengthFilter(MAX_ENTRY_LENGTH + 2))
        }
        val feedback = label("", 14).apply { visibility = View.GONE }
        val editorView = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(input)
            addView(feedback)
        }
        val dialog = AlertDialog.Builder(this).setTitle(if (doc == null) "Add document" else "Edit document")
            .setView(editorView).setNegativeButton("Cancel", null).setPositiveButton("Save", null)
        if (doc != null) dialog.setNeutralButton("Delete") { _, _ ->
            AlertDialog.Builder(this).setMessage("Delete this saved document?")
                .setNegativeButton("Cancel", null).setPositiveButton("Delete") { _, _ ->
                    try {
                        store.delete(doc)
                        latest = null
                        showNotice("Document deleted.")
                        renderDocuments()
                    } catch (e: SQLException) {
                        showNotice("Could not delete document: ${e.message.orEmpty()}")
                    }
                }.show()
        }
        val shown = dialog.show()
        shown.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val body = input.text.toString()
            val error = when {
                body.isBlank() -> "Enter some text."
                body.length > MAX_ENTRY_LENGTH -> SPLIT_ENTRY
                else -> null
            }
            if (error != null) {
                feedback.text = error
                feedback.visibility = View.VISIBLE
                return@setOnClickListener
            }
            try {
                store.save(doc, body)
                latest = null
                shown.dismiss()
                showNotice("Document saved.")
                renderDocuments()
            } catch (e: SQLException) {
                feedback.text = "Could not save document: ${e.message.orEmpty()}"
                feedback.visibility = View.VISIBLE
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refresh()
        handleRun("resume")
    }
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        refresh()
        handleRun("newIntent")
    }
    private fun showNotice(message: String) {
        notice = message
        status.text = message
    }

    private fun refresh() {
        val missing = files.unavailable()
        if (!busy) status.text = when {
            missing.isNotEmpty() -> "Copy or replace these files in files/models and reopen the app:\n" + missing.joinToString("\n")
            notice.isNotEmpty() -> notice
            editing -> "Tap a document to edit or delete it."
            else -> ""
        }
        tab.isEnabled = !busy
        if (!editing) {
            action.isEnabled = !busy && missing.isEmpty()
            field.isEnabled = !busy
        }
    }

    // A private request file supports any UTF-8 question without shell quoting. The button owns inference.
    private fun trace(message: String, error: Exception? = null) {
        if (BuildConfig.DEBUG) Log.d("SearchRequest", message, error)
    }

    private fun handleRun(event: String) {
        val request = File(filesDir, "request.json")
        trace("$event requestPresent=${request.isFile} busy=$busy")
        if (busy || !request.isFile) return
        val missing = files.unavailable()
        if (missing.isNotEmpty()) {
            trace("Request deferred: $missing")
            return
        }
        try {
            val args = JSONObject(request.readText())
            val name = args.getString("name")
            require(name.matches(Regex("[a-zA-Z0-9_-]{1,64}"))) { "Invalid recording name" }
            val question = args.getString("question")
            val dir = File(filesDir, "runs")
            require(!File(dir, "$name.json").exists() && !File(dir, "$name.png").exists()) { "Recording name already used" }
            check(request.delete()) { "Cannot consume recording request" }
            if (editing) showPage(false)
            trace("run=$name request consumed")
            record = name
            field.setText(question)
            action.performClick()
        } catch (e: Exception) {
            trace("Request read failed", e)
            showNotice(e.message ?: "Could not read recording request.")
        }
    }

    private fun submit() {
        if (busy || !action.isEnabled) return
        val name = record
        record = null
        refresh()
        if (!action.isEnabled) return
        val question = field.text.toString()
        val error = when {
            question.isBlank() -> "Enter a question."
            question.length > MAX_ENTRY_LENGTH -> SPLIT_ENTRY
            else -> null
        }
        if (error != null) {
            latest = null
            content.removeAllViews()
            if (name != null) trace("run=$name question validation failed")
            field.error = error
            showNotice(error)
            return
        }
        field.error = null
        notice = ""
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(field.windowToken, 0)
        busy = true
        latest = null
        content.removeAllViews()
        status.text = "Searching saved documents…"
        refresh()
        worker.execute {
            try {
                val saved = store.all()
                require(saved.isNotEmpty()) { "No saved documents. Open Documents to add one." }
                if (name != null) trace("run=$name worker documents=${saved.size} cached=${saved.count { it.vector != null }}")
                val current = engine ?: Embedder(applicationContext, files).also { engine = it }
                if (name != null) trace("run=$name encoder ready, starting search")
                val result = search(question, saved, store, current)
                if (name != null) trace("run=$name ranking complete")
                runOnUiThread {
                    if (!isDestroyed) {
                        latest = result
                        display(result)
                        if (name == null) finishSearch() else {
                            if (BuildConfig.DEBUG) {
                                val focus = currentFocus
                                val target = when (focus) {
                                    root -> "root"
                                    field -> "question"
                                    action -> "search"
                                    tab -> "documents"
                                    else -> focus?.javaClass?.simpleName ?: "none"
                                }
                                Log.d("SearchFocus", "run=$name focused=$target rootFocused=${root.isFocused} touchMode=${root.isInTouchMode}")
                            }
                            status.text = ""
                            root.postOnAnimation { root.post { capture(name, result) } }
                        }
                    }
                }
            } catch (e: Exception) {
                if (name != null) trace("run=$name search failed", e)
                runOnUiThread {
                    if (!isDestroyed) {
                        finishSearch()
                        showNotice(e.message ?: "Search failed. Check the files in files/models.")
                    }
                }
            }
        }
    }

    private fun finishSearch() { busy = false; refresh() }
    private fun display(result: SearchResult) {
        content.removeAllViews()
        content.addView(label(result.question, 19, true))
        content.addView(label(String.format(Locale.ROOT,
            "Embed %.2f ms · Rank %.2f ms\n%d of %d documents share an ASCII word or number",
            result.embedMs, result.rankMs, result.shared, result.total), 14))
        if (result.skipped.isNotEmpty()) {
            content.addView(label("Over 128 tokens · edit to include in results", 15, true))
            result.skipped.forEach { (doc, count) ->
                content.addView(label("${doc.text.take(36)}… ($count tokens)", 14))
            }
        }
        if (result.hits.isEmpty()) content.addView(label("No searchable documents. Add or edit a document."))
        for ((index, hit) in result.hits.take(5).withIndex()) {
            content.addView(label(String.format(Locale.ROOT, "%d   Cosine %.4f", index + 1, hit.cosine), 15, true))
            content.addView(label(hit.document.text))
        }
        scroll?.scrollTo(0, 0)
    }

    private fun capture(name: String, result: SearchResult) {
        if (isDestroyed) return
        try {
            val dir = File(filesDir, "runs").apply { mkdirs() }
            val bitmap = Bitmap.createBitmap(root.width, root.height, Bitmap.Config.ARGB_8888)
            try {
                root.draw(Canvas(bitmap))
                File(dir, "$name.png.part").let { part ->
                    part.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
                    check(part.renameTo(File(dir, "$name.png")))
                }
            } finally { bitmap.recycle() }
            File(dir, "$name.json.part").let { part ->
                part.writeText(result.json().toString(2))
                check(part.renameTo(File(dir, "$name.json")))
            }
            trace("run=$name PNG and JSON committed")
            finishSearch()
        } catch (e: Exception) {
            trace("run=$name capture failed", e)
            finishSearch()
            showNotice(e.message ?: "Could not save the recording.")
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        val question = if (editing) draft else field.text.toString()
        if (question.length <= MAX_ENTRY_LENGTH) outState.putString("draft", question)
        super.onSaveInstanceState(outState)
    }
    override fun onDestroy() {
        worker.execute { engine?.close(); store.close() }
        worker.shutdown()
        super.onDestroy()
    }
}
