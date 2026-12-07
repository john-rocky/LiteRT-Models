package com.johnrocky.notesrerank

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.text.InputFilter
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import org.json.JSONArray
import org.json.JSONObject

class MainActivity : Activity() {
  private val worker = Executors.newSingleThreadExecutor()
  private lateinit var store: DocumentStore
  private lateinit var models: ModelFiles
  private var graphs: AndroidGraphs? = null
  private var search: Search? = null
  private var index = emptyList<Pair<Document, FloatArray>>()
  private var generation = 0
  private var auto = false
  private lateinit var root: LinearLayout
  private lateinit var field: EditText
  private lateinit var ask: Button
  private lateinit var notes: Button
  private lateinit var download: Button
  private lateinit var stage: TextView
  private lateinit var footer: TextView
  private lateinit var cards: ResultCards
  private var dialog: AlertDialog? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    store = DocumentStore(applicationContext)
    models = ModelFiles(File(filesDir, "models"), assets.open("models.tsv"))
    buildScreen()
    launch(intent, savedInstanceState?.getString("query"))
  }

  private fun keepVisible(take: Boolean) {
    val debug = applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0
    if (!debug && !take) return
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
      setShowWhenLocked(true)
      setTurnScreenOn(true)
    }
    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    launch(intent, null)
  }

  private fun launch(intent: Intent, restored: String?) {
    dialog?.dismiss()
    auto = intent.getBooleanExtra("autostart", false)
    keepVisible(auto)
    field.setText(restored ?: intent.getStringExtra("query").orEmpty())
    prepare()
  }

  private fun button(title: String, onClick: () -> Unit) =
    Button(this).apply {
      text = title
      isAllCaps = false
      setOnClickListener { onClick() }
    }

  private fun buildScreen() {
    root =
      LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(night)
        isFocusableInTouchMode = true
        defaultFocusHighlightEnabled = false
        @Suppress("DEPRECATION")
        setOnApplyWindowInsetsListener { view, insets ->
          view.setPadding(
            dp(16) + insets.systemWindowInsetLeft,
            dp(8) + insets.systemWindowInsetTop,
            dp(16) + insets.systemWindowInsetRight,
            dp(8) + insets.systemWindowInsetBottom,
          )
          insets
        }
      }
    setContentView(root)
    val header = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
    header.addView(label("Ask your notes", 25, ink, true), LinearLayout.LayoutParams(0, -2, 1f))
    notes = button("Notes") { openNotes() }
    header.addView(notes)
    root.addView(header)
    val prompt = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
    field =
      EditText(this).apply {
        hint = "Ask a question"
        textSize = 18f
        setTextColor(ink)
        minLines = 1
        maxLines = 3
        filters = arrayOf(InputFilter.LengthFilter(4096))
        imeOptions = EditorInfo.IME_ACTION_SEARCH
        setOnEditorActionListener { _, id, _ ->
          if (id == EditorInfo.IME_ACTION_SEARCH) {
            ask.performClick()
            true
          } else false
        }
      }
    prompt.addView(field, LinearLayout.LayoutParams(0, -2, 1f))
    ask =
      button("Ask") { submit() }
        .apply {
          setTextColor(night)
          backgroundTintList = android.content.res.ColorStateList.valueOf(mint)
        }
    prompt.addView(ask)
    root.addView(prompt)
    stage = label("", 14, muted).apply { setPadding(0, dp(9), 0, dp(8)) }
    root.addView(stage)
    download = button("Download models") { prepare(fetch = true) }
    root.addView(download)
    cards = ResultCards(this)
    footer = label("", 16, Color.argb(217, 255, 255, 255)).apply {
      setSingleLine()
      typeface = Typeface.create("sans-serif-condensed", Typeface.NORMAL)
    }
    val results = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      addView(cards)
      addView(HorizontalScrollView(context).apply {
        isHorizontalScrollBarEnabled = false
        addView(footer)
      })
    }
    root.addView(ScrollView(this).apply { addView(results) }, LinearLayout.LayoutParams(-1, 0, 1f))
  }

  private fun busy(working: Boolean) {
    notes.isEnabled = !working
    ask.isEnabled = !working && search != null && index.isNotEmpty()
    field.isEnabled = !working
  }

  private fun post(run: Int, action: () -> Unit) = runOnUiThread {
    if (!isDestroyed && !isFinishing && run == generation) action()
  }

  private fun background(run: Int, action: () -> Unit) {
    worker.execute {
      try {
        action()
      } catch (e: Exception) {
        post(run) {
          busy(false)
          stage.text = e.localizedMessage ?: "Could not search. Try again."
          download.visibility = if (search == null) View.VISIBLE else View.GONE
        }
      }
    }
  }

  private fun prepare(fetch: Boolean = false) {
    val run = ++generation
    busy(true)
    cards.clear()
    footer.text = ""
    download.visibility = View.GONE
    stage.text = if (fetch) "Downloading models · 0%" else "Preparing notes…"
    background(run) {
      if (fetch)
        models.download { percent -> post(run) { stage.text = "Downloading models · $percent%" } }
      if (search == null) {
        val verified = models.verify()
        // Both pinned files have identical BPE and templates with truncation disabled.
        val tokenizer = SearchTokenizer(verified.getValue("embed/tokenizer.json"))
        val loaded = AndroidGraphs(applicationContext, verified)
        graphs = loaded
        search = Search(tokenizer, loaded)
      }
      val current = checkNotNull(search)
      index = emptyList()
      var skipped = 0
      index =
        store.all().mapNotNull { saved ->
          if (saved.vector != null) return@mapNotNull saved.doc to saved.vector
          if ((saved.tokenCount ?: 0) > 128) {
            skipped++
            return@mapNotNull null
          }
          var count = 0
          try {
            val vector = current.embed(saved.doc.text) { count = it }
            store.cache(saved.doc, count, vector)
            saved.doc to vector
          } catch (e: TextTooLong) {
            store.cache(saved.doc, e.tokens, null)
            skipped++
            null
          }
        }
      post(run) {
        busy(false)
        stage.text =
          when {
            skipped > 0 -> "Open Notes to shorten $skipped over the 128-token limit."
            index.isEmpty() -> "Add a note to start searching."
            else -> ""
          }
        if (auto && index.isNotEmpty()) {
          busy(true)
          after(run, 500) {
            busy(false)
            submit()
          }
        }
      }
    }
  }

  private fun submit() {
    if (!ask.isEnabled) return
    val question = field.text.toString().trim()
    if (question.isEmpty()) {
      field.error = "Enter a question."
      return
    }
    val take = auto
    auto = false
    val run = ++generation
    val current = checkNotNull(search)
    (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(
      field.windowToken,
      0,
    )
    busy(true)
    cards.clear()
    footer.text = ""
    stage.text = "Searching…"
    background(run) {
      val hits = current.find(question, index)
      post(run) {
        stage.text = "Search · hs-embed-1"
        cards.show(hits)
        after(run, 1800) { rerank(run, current, question, hits, take) }
      }
    }
  }

  private fun after(run: Int, delayMs: Long, action: () -> Unit) {
    root.postDelayed({ if (run == generation && !isDestroyed) action() }, delayMs)
  }

  private fun rerank(run: Int, current: Search, question: String, hits: List<Hit>, take: Boolean) {
    background(run) {
      val start = SystemClock.elapsedRealtimeNanos()
      var elapsed = 0.0
      val answers =
        current.reorder(question, hits) {
          elapsed = (SystemClock.elapsedRealtimeNanos() - start) / 1e6
        }
      post(run) {
        stage.text = "Reranked · hs-rerank-1"
        cards.show(hits, answers)
        val noun = if (answers.size == 1) "note" else "notes"
        footer.text =
          String.format(
            Locale.US,
            "Reranked %d %s in %.0f ms · %s · offline",
            answers.size,
            noun,
            elapsed,
            Build.MODEL,
          )
        if (take)
          after(run, 550) {
            background(run) {
              record(question, hits, answers, elapsed)
              post(run) { busy(false) }
            }
          }
        else busy(false)
      }
    }
  }

  private fun record(query: String, hits: List<Hit>, answers: List<Answer>, ms: Double) {
    val line =
      JSONObject()
        .apply {
          put("query", query)
          put(
            "step1",
            JSONArray().apply {
              hits.forEach { put(JSONObject().put("id", it.document.id).put("cosine", it.cosine)) }
            },
          )
          put(
            "step2",
            JSONArray().apply {
              answers.forEach {
                put(JSONObject().put("id", it.document.id).put("probability", it.probability))
              }
            },
          )
          put("step2_ms", ms)
          put("device_model", Build.MODEL)
          put("backend", "LiteRT 2.3.0 CPU · 4 threads")
        }
        .toString()
    val part = File(filesDir, "take.jsonl.part")
    part.writeText(line + "\n")
    check(part.renameTo(File(filesDir, "take.jsonl"))) { "Could not save the take." }
    Log.i("NotesRerankTake", line)
  }

  private fun openNotes() {
    val saved = store.all()
    dialog =
      AlertDialog.Builder(this)
        .setTitle("Saved notes")
        .setItems(
          saved
            .map {
              if ((it.tokenCount ?: 0) > 128) "Shorten note · ${it.doc.text}" else it.doc.text
            }
            .toTypedArray()
        ) { _, index ->
          edit(saved[index].doc)
        }
        .setNegativeButton("Close", null)
        .setPositiveButton("Add note") { _, _ -> edit(null) }
        .show()
  }

  private fun edit(doc: Document?) {
    val input =
      EditText(this).apply {
        hint = "Write a note"
        setText(doc?.text)
        minLines = 3
        maxLines = 8
        filters = arrayOf(InputFilter.LengthFilter(4096))
      }
    val builder =
      AlertDialog.Builder(this)
        .setTitle(if (doc == null) "Add note" else "Edit note")
        .setView(input)
        .setPositiveButton("Save", null)
        .setNegativeButton("Cancel") { _, _ -> openNotes() }
    if (doc != null)
      builder.setNeutralButton("Delete") { _, _ ->
        dialog =
          AlertDialog.Builder(this)
            .setMessage("Delete this note?")
            .setNegativeButton("Cancel") { _, _ -> edit(doc) }
            .setPositiveButton("Delete") { _, _ ->
              store.delete(doc)
              prepare()
            }
            .show()
      }
    val editor = builder.show()
    dialog = editor
    editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
      val body = input.text.toString().trim()
      if (body.isEmpty()) {
        input.error = "Write a note first."
        return@setOnClickListener
      }
      store.save(doc, body)
      editor.dismiss()
      prepare()
    }
  }

  override fun onSaveInstanceState(outState: Bundle) {
    outState.putString("query", field.text.toString())
    super.onSaveInstanceState(outState)
  }

  override fun onDestroy() {
    generation++
    worker.execute {
      graphs?.close()
      store.close()
    }
    worker.shutdown()
    super.onDestroy()
  }
}
