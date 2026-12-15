package com.johnrocky.photosearch

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.text.InputType
import android.util.Log
import android.view.*
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.*
import androidx.core.view.OneShotPreDrawListener
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.gson.Gson
import java.io.File
import java.util.Locale

internal fun modelLabel(count: Int, device: String) =
    "Mistral-Multimodal-Embed-1B · $count photos · $device · offline"

internal fun timeLabel(totalMs: Double) =
    String.format(Locale.US, "Found in %.1f s · on this phone", totalMs / 1000.0)

internal fun similarityLabel(value: Double) = String.format(Locale.US, "similarity %.2f", value)

internal fun startsFromCurrent(launch: Intent) = launch.getBooleanExtra("from_current", false)

class MainActivity : Activity() {
    private lateinit var gallery: Gallery
    private lateinit var grid: RecyclerView
    private lateinit var tiles: Tiles
    private lateinit var query: EditText
    private lateinit var find: Button
    private lateinit var meta: TextView
    private lateinit var note: TextView
    private lateinit var progress: ProgressBar
    private lateinit var download: Button
    private var fromCurrent = false
    private var state: GalleryState? = null
    private var result: Result? = null
    private var pending: String? = null
    private var scheduled = false
    private var generation = 0
    private var searching = false
    private val dark = 0xff101314.toInt()
    private val accent = 0xffcbf8df.toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        gallery = Gallery.get(this)
        val root =
            LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundColor(dark)
                isFocusableInTouchMode = true
                setOnApplyWindowInsetsListener { v, insets ->
                    val pad =
                        insets.getInsets(
                            WindowInsets.Type.systemBars() or
                                WindowInsets.Type.ime() or
                                WindowInsets.Type.displayCutout()
                        )
                    v.setPadding(pad.left, pad.top, pad.right, pad.bottom)
                    insets
                }
            }
        window.setDecorFitsSystemWindows(false)
        setContentView(root)
        val bar =
            LinearLayout(this).apply {
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(8), dp(4), dp(4), 0)
            }
        root.addView(bar)
        query =
            EditText(this).apply {
                hint = "Search photos"
                setTextColor(Color.WHITE)
                setHintTextColor(0xffb5bdb8.toInt())
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
                setHorizontallyScrolling(false)
                setLines(2)
                gravity = Gravity.START or Gravity.CENTER_VERTICAL
                textSize = 22f
                imeOptions = EditorInfo.IME_ACTION_SEARCH
                setPadding(dp(10), dp(4), dp(6), dp(4))
                background = rounded(0xff262c29.toInt(), dp(10).toFloat())
                setOnEditorActionListener { _, action, _ ->
                    if (action == EditorInfo.IME_ACTION_SEARCH) {
                        find.performClick()
                        true
                    } else false
                }
            }
        bar.addView(query, LinearLayout.LayoutParams(0, -2, 1f))
        find =
            Button(this).apply {
                text = "Find"
                textSize = 18f
                isAllCaps = false
                minWidth = 0
                minimumWidth = 0
                setTextColor(dark)
                background = rounded(accent, dp(10).toFloat())
                setPadding(dp(13), 0, dp(13), 0)
                setOnClickListener {
                    pending = null
                    search(false)
                }
            }
        bar.addView(find, LinearLayout.LayoutParams(-2, -1).apply { leftMargin = dp(4) })
        val details = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        root.addView(details)
        meta =
            small().apply {
                setTextColor(0xd9ffffff.toInt())
                details.addView(this, LinearLayout.LayoutParams(0, -2, 1f))
            }
        details.addView(icon(true) { pick() }, dp(48), dp(48))
        details.addView(icon(false) { credits() }, dp(48), dp(48))
        note = small().also { root.addView(it) }
        progress =
            ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).also {
                root.addView(it, -1, dp(4))
            }
        download =
            Button(this).apply {
                text = "Download models"
                isAllCaps = false
                setOnClickListener {
                    isEnabled = false
                    gallery.download()
                }
            }
        root.addView(
            download,
            LinearLayout.LayoutParams(-2, -2).apply { gravity = Gravity.CENTER_HORIZONTAL },
        )
        tiles = Tiles(applicationContext)
        grid =
            RecyclerView(this).apply {
                contentDescription = "Sample photos"
                adapter = tiles
                layoutManager =
                    GridLayoutManager(this@MainActivity, 6).apply {
                        spanSizeLookup =
                            object : GridLayoutManager.SpanSizeLookup() {
                                override fun getSpanSize(position: Int) = tiles.span(position)
                            }
                    }
                itemAnimator = TileAnimator()
            }
        root.addView(grid, LinearLayout.LayoutParams(-1, 0, 1f))
        download.visibility = View.GONE
        note.visibility = View.GONE
        gallery.observe = { render(it) }
        readLaunch(intent)
        gallery.refresh()
    }

    private fun small() =
        TextView(this).apply {
            textSize = 16f
            setTextColor(0xffc3cbc5.toInt())
            setPadding(dp(12), dp(5), dp(8), dp(5))
        }

    private fun icon(add: Boolean, clicked: () -> Unit): View =
        object : View(this) {
            val pen =
                Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.WHITE
                    style = Paint.Style.STROKE
                    strokeWidth = 1.6f
                    strokeCap = Paint.Cap.ROUND
                }

            init {
                contentDescription = if (add) "Add photos" else "Photo credits"
                isFocusable = true
                isClickable = true
                setOnClickListener { clicked() }
            }

            override fun onDraw(canvas: Canvas) {
                super.onDraw(canvas)
                canvas.save()
                canvas.translate(width / 2f, height / 2f)
                canvas.scale(resources.displayMetrics.density, resources.displayMetrics.density)
                if (add) {
                    canvas.drawRoundRect(-10f, -8f, 7f, 9f, 2f, 2f, pen)
                    canvas.drawLine(-8f, 6f, -3f, 0f, pen)
                    canvas.drawLine(-3f, 0f, 1f, 4f, pen)
                    canvas.drawLine(7f, -12f, 7f, -4f, pen)
                    canvas.drawLine(3f, -8f, 11f, -8f, pen)
                } else {
                    canvas.drawCircle(0f, 0f, 9f, pen)
                    canvas.drawLine(0f, 0f, 0f, 5f, pen)
                    canvas.drawPoint(0f, -4f, pen)
                }
                canvas.restore()
            }
        }

    private fun keepVisible(autostart: Boolean) {
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0 && !autostart) return
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        readLaunch(intent)
    }

    private fun readLaunch(launch: Intent) {
        generation++
        scheduled = false
        searching = false
        val auto = launch.getBooleanExtra("autostart", false)
        keepVisible(auto)
        launch.getStringExtra("query")?.let { query.setText(it) }
        pending = if (auto) query.text.toString() else null
        fromCurrent = auto && startsFromCurrent(launch)
        if (!fromCurrent) result = null
        state?.let { render(it) }
        if (!fromCurrent) grid.scrollToPosition(0)
    }

    private fun render(s: GalleryState) {
        state = s
        meta.text = modelLabel(s.photos.size, Build.MODEL)
        note.text = s.status
        note.visibility = if (s.status.isEmpty()) View.GONE else View.VISIBLE
        download.visibility = if (s.needsModels) View.VISIBLE else View.GONE
        download.isEnabled = s.needsModels
        val indexing = s.ready && s.indexed < s.photos.size && s.status.startsWith("Indexing")
        progress.visibility = if (indexing) View.VISIBLE else View.GONE
        progress.max = s.photos.size
        progress.progress = s.indexed
        find.isEnabled = s.ready && s.indexed > 0 && !searching
        tiles.show(s.photos, s.thumbnails, result)
        if (pending != null && s.readyForTake && !scheduled) {
            scheduled = true
            val token = generation
            afterGridAnimation {
                grid.postDelayed(
                    {
                        if (token == generation && pending != null && !isDestroyed) {
                            scheduled = false
                            if (state?.readyForTake == true) {
                                pending = null
                                search(true)
                            }
                        }
                    },
                    if (fromCurrent) 800L else 1000L,
                )
            }
        }
    }

    private fun afterGridAnimation(action: () -> Unit) {
        OneShotPreDrawListener.add(grid) {
            grid.postOnAnimation {
                val animator = grid.itemAnimator
                if (animator == null) action() else animator.isRunning { action() }
            }
        }
        grid.invalidate()
    }

    private fun recordTake(token: Int, r: Result) {
        if (token != generation || isDestroyed) return
        val hero = grid.findViewHolderForAdapterPosition(0) as? Tiles.Holder
        val visible =
            (0..2).mapNotNull { grid.findViewHolderForAdapterPosition(it) as? Tiles.Holder }
        if (hero == null || visible.any { it.photo.drawable == null }) {
            grid.postDelayed({ recordTake(token, r) }, 50)
            return
        }
        val line =
            Gson()
                .toJson(
                    mapOf(
                        "query" to r.query,
                        "top10" to r.hits.take(10),
                        "text_graph_ms" to r.graphMs,
                        "total_ms" to r.totalMs,
                        "device_model" to Build.MODEL,
                        "from_current" to fromCurrent,
                        "backend" to "LiteRT 2.2.0 CPU · 4 threads",
                        "N" to r.hits.size,
                    )
                )
        File(filesDir, "take.jsonl").appendText(line + "\n")
        Log.i("PhotoSearchTake", line)
    }

    private fun search(take: Boolean) {
        val phrase = query.text.toString()
        if (phrase.isBlank()) {
            query.requestFocus()
            return
        }
        val token = ++generation
        searching = true
        find.isEnabled = false
        getSystemService(InputMethodManager::class.java)
            .hideSoftInputFromWindow(query.windowToken, 0)
        query.clearFocus()
        gallery.search(phrase) completed@{ outcome ->
            if (isDestroyed || token != generation) return@completed
            searching = false
            outcome
                .onSuccess { r ->
                    result = r
                    state?.let { render(it) }
                    grid.scrollToPosition(0)
                    if (take) {
                        grid.postDelayed({ afterGridAnimation { recordTake(token, r) } }, 650)
                    }
                }
                .onFailure {
                    toast(it.message ?: "Search failed")
                    state?.let(::render)
                }
        }
    }

    private fun toast(text: String) {
        Toast.makeText(this, text, Toast.LENGTH_LONG).show()
    }

    private fun pick() {
        startActivityForResult(
            Intent(MediaStore.ACTION_PICK_IMAGES).apply {
                type = "image/*"
                putExtra(MediaStore.EXTRA_PICK_IMAGES_MAX, MediaStore.getPickImagesMaxLimit())
            },
            17,
        )
    }

    @Deprecated("System photo-picker result")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 17 && resultCode == RESULT_OK && data != null) {
            val clip = data.clipData
            val list =
                if (clip != null) (0 until clip.itemCount).map { clip.getItemAt(it).uri }
                else listOfNotNull(data.data)
            gallery.add(list) { if (!isDestroyed) toast(it) }
        }
    }

    private fun credits() {
        val photos = state?.photos.orEmpty().filter { it.page.isNotEmpty() }
        val entries = photos.map { "${it.id} · ${it.author}\n${it.title}\n${it.page}" }
        AlertDialog.Builder(this)
            .setTitle("Sample photos · CC0")
            .setItems(entries.toTypedArray()) { _, i ->
                startActivity(Intent(Intent.ACTION_VIEW, android.net.Uri.parse(photos[i].page)))
            }
            .setNegativeButton("Close", null)
            .show()
    }

    override fun onDestroy() {
        generation++
        gallery.observe = null
        super.onDestroy()
    }
}
