package com.talkrehearsal.demo

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.text.SpannableString
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.util.AtomicFile
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.ViewTreeObserver
import android.view.WindowInsets
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private companion object {
        val worker = Executors.newSingleThreadExecutor()
        var loaded = false // Only accessed on worker.
        const val TAG = "TalkRehearsal"
        const val PICK = 2
        const val MIC = 3
    }

    private lateinit var record: RecordView
    private lateinit var status: TextView
    private lateinit var transcript: TextView
    private lateinit var scroll: ScrollView
    private lateinit var chip: TextView
    private lateinit var pick: Button
    private val examples = mutableListOf<Button>()
    private var model: File? = null
    private var capture: Capture? = null
    @Volatile private var closed = false
    private var busy = true
    // Set by the hide_timing extra: keep second counts off the screen (screen recordings).
    private var hideTiming = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        screen()
        prepare(auto = savedInstanceState == null)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (!busy) startIntent()
    }

    private fun ui(action: () -> Unit) = runOnUiThread { if (!closed) action() }
    private fun dp(size: Int) = (resources.displayMetrics.density * size).roundToInt()
    private fun label(value: String, size: Float, color: Int = PAPER) =
        TextView(this).apply { text = value; textSize = size; setTextColor(color) }

    private fun shape(fill: Int, radius: Int, border: Int? = null) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(radius).toFloat()
        if (border != null) setStroke(dp(1), border)
    }
    private fun button(title: String, click: () -> Unit) = Button(this).apply {
        text = title
        textSize = 16f
        isAllCaps = false
        isSoundEffectsEnabled = false
        setTextColor(PAPER)
        background = shape(0xff1b251e.toInt(), 12, 0xff364338.toInt())
        setOnClickListener { click() }
    }

    private fun screen() {
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(22), dp(24), dp(24))
        }
        fun row(view: View, height: Int = -2, top: Int = 0) =
            page.addView(view, LinearLayout.LayoutParams(-1, if (height > 0) dp(height) else height).apply {
                topMargin = dp(top)
            })
        scroll = ScrollView(this).apply {
            setBackgroundColor(INK)
            isFillViewport = true
            addView(page)
            setOnApplyWindowInsetsListener { v, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
                insets
            }
        }
        row(label("Verbatim Notes", 35f).apply { typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL) })
        row(label("${Model.LABEL}  /  English  /  on this phone", 15f, MUTED), top = 3)
        record = RecordView(this).apply { setOnClickListener {
            when {
                capture != null -> capture?.stopping = true
                model == null -> prepare(auto = true)
                checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED ->
                    take("microphone", true, null)
                else -> requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC)
            }
        } }
        row(record, 204, 14)
        status = label("Preparing model…", 14f, MUTED).apply { gravity = Gravity.CENTER }
        row(status, top = 4)
        val header = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        header.addView(label("Transcript", 22f), LinearLayout.LayoutParams(0, -2, 1f))
        chip = label("fillers ×0", 15f, 0xffffdf72.toInt()).apply {
            setPadding(dp(12), dp(5), dp(12), dp(5))
            background = shape(0xff35321e.toInt(), 20)
        }
        header.addView(chip)
        row(header, top = 24)
        transcript = label("Record a take or choose a WAV.", 24f, MUTED).apply {
            setLineSpacing(dp(2).toFloat(), 1f)
            setTextIsSelectable(true)
            isSoundEffectsEnabled = false
        }
        row(transcript, top = 10)
        pick = button("Pick a WAV") {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "audio/*"
            }, PICK)
        }
        row(pick, 50, 24)
        val pair = LinearLayout(this)
        listOf("standup" to "standup_synth.wav", "af_heart" to "tts_t1_af_heart.wav").forEachIndexed { i, (_, name) ->
            val b = button("Example ${i + 1}") {
                take(name, false) { Pcm.decode(assets.open("examples/$name")) }
            }
            examples += b
            pair.addView(b, LinearLayout.LayoutParams(0, dp(48), 1f).apply { if (i == 1) leftMargin = dp(8) })
        }
        row(pair, top = 8)
        row(label("Examples: synthetic Kokoro-82M voices (Apache-2.0). Example 1 is a made-up 2-minute stand-up with four voices. The uh, um and repeats were scripted.", 13f, MUTED), top = 12)
        setContentView(scroll)
    }

    private fun controls(working: Boolean) {
        busy = working
        record.keepScreenOn = working
        record.recording = capture != null
        record.isEnabled = !working || capture != null
        pick.isEnabled = !working && model != null
        examples.forEach { it.isEnabled = pick.isEnabled }
    }

    private fun prepare(auto: Boolean) {
        controls(true)
        worker.execute {
            try {
                val file = Model.obtain(filesDir) { ui { status.text = it } }
                ui {
                    model = file
                    controls(false)
                    status.setText(R.string.ready)
                    if (auto) startIntent()
                }
            } catch (e: Exception) {
                ui { failure(e, "Tap Record to retry") }
            }
        }
    }

    private fun startIntent() {
        val path = intent.getStringExtra("input") ?: return
        val fake = intent.getBooleanExtra("fake_record", false)
        hideTiming = intent.getBooleanExtra("hide_timing", false)
        if (!fake && !intent.getBooleanExtra("autostart", false)) return
        take(File(path).name, fake) {
            val file = File(path).let { if (it.isAbsolute) it else File(filesDir, path) }.canonicalFile
            require(file.toPath().startsWith(filesDir.canonicalFile.toPath()) && file.extension.equals("wav", true)) {
                "Take input must be a WAV in the app files directory"
            }
            Pcm.decode(file.inputStream())
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == MIC && !busy) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) take("microphone", true, null)
            else status.setText(R.string.mic_permission)
        }
    }

    @Deprecated("Platform document picker callback")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri: Uri = data?.data ?: return
        if (requestCode == PICK && resultCode == RESULT_OK && !busy) {
            take("picked WAV", false) { Pcm.decode(requireNotNull(contentResolver.openInputStream(uri))) }
        }
    }

    private fun take(name: String, animate: Boolean, source: (() -> FloatArray)? = null) {
        val file = model ?: return
        if (busy) return
        val recorder = if (animate) Capture() else null
        capture = recorder
        controls(true)
        record.reset()
        record.total = LIMIT
        status.text = if (!animate) "Reading WAV…" else if (hideTiming) "Recording…" else "Recording · 0.0 s"
        // A new take starts from an empty transcript, not the last take's text.
        transcript.setTextColor(MUTED)
        transcript.text = ""
        chip.text = getString(R.string.filler_count, 0)
        worker.execute {
            try {
                val input = source?.invoke()
                if (input != null) ui { record.total = input.size }
                val pcm = recorder?.run(input) { n, peak ->
                    ui {
                        record.frame(n, peak)
                        if (!hideTiming) status.text = String.format(Locale.US, "Recording · %.1f s", n.toDouble() / RATE)
                    }
                } ?: requireNotNull(input)
                if (closed) return@execute
                ui { capture = null; controls(true); status.setText(R.string.transcribing) }
                var loadMs = 0L
                if (!loaded) {
                    val cache = File(filesDir, "omni-cache")
                    check(cache.isDirectory || cache.mkdirs()) { "Could not create engine cache" }
                    val start = SystemClock.elapsedRealtime()
                    NativeEngine.load(file.absolutePath, cache.absolutePath)
                    loadMs = SystemClock.elapsedRealtime() - start
                    loaded = true
                }
                val start = SystemClock.elapsedRealtime()
                val cuts = Chunks.boundaries(pcm)
                val pieces = mutableListOf<String>()
                for (k in 0 until cuts.size - 1) {
                    if (cuts.size > 2) ui { status.text = getString(R.string.transcribing_part, k + 1, cuts.size - 1) }
                    pieces += NativeEngine.transcribe(pcm.copyOfRange(cuts[k], cuts[k + 1])).trim()
                    if (cuts.size > 2 && k < cuts.size - 2) {
                        val sofar = pieces.joinToString(" ")
                        ui { transcript.setTextColor(PAPER); transcript.text = sofar; follow() }
                    }
                }
                val text = pieces.joinToString(" ")
                val elapsed = SystemClock.elapsedRealtime() - start
                val seconds = pcm.size.toDouble() / RATE
                val marks = Fillers.match(text)
                val json = JSONObject().put("input", name).put("audio_seconds", seconds)
                    .put("engine_load_ms", loadMs).put("transcribe_ms", elapsed)
                    .put("text", text).put("filler_count", marks.count)
                    .put("cuts_s", org.json.JSONArray(cuts.map { it.toDouble() / RATE }))
                    .put("pieces", org.json.JSONArray(pieces))
                val result = AtomicFile(File(filesDir, "take.json"))
                val output = result.startWrite()
                try {
                    output.write(json.toString().toByteArray(Charsets.UTF_8))
                    result.finishWrite(output)
                } catch (e: Exception) {
                    result.failWrite(output)
                    throw e
                }
                Log.i(TAG, json.toString())
                ui {
                    val styled = SpannableString(text)
                    for (range in marks.ranges) {
                        styled.setSpan(BackgroundColorSpan(0xffffdf72.toInt()), range.first, range.last + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        styled.setSpan(ForegroundColorSpan(INK), range.first, range.last + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    }
                    transcript.setTextColor(PAPER)
                    transcript.text = styled
                    follow()
                    chip.text = getString(R.string.filler_count, marks.count)
                    status.text = if (hideTiming) "Transcribed on the phone"
                        else String.format(Locale.US, "%.2f s audio  ·  %.2f s transcription", seconds, elapsed / 1000.0)
                    controls(false)
                }
            } catch (e: Exception) {
                ui { failure(e) }
            } catch (e: LinkageError) {
                ui { failure(e) }
            }
        }
    }

    // Keep the newest text in view while a long take fills in.
    private fun follow() {
        // After the next layout, bring the transcript's last line to the bottom of the screen (page coordinates).
        val observer = scroll.viewTreeObserver
        observer.addOnPreDrawListener(object : ViewTreeObserver.OnPreDrawListener {
            override fun onPreDraw(): Boolean {
                if (observer.isAlive) observer.removeOnPreDrawListener(this)
                val y = transcript.bottom + dp(16) - (scroll.height - scroll.paddingTop - scroll.paddingBottom)
                scroll.smoothScrollTo(0, maxOf(0, y))
                return true
            }
        })
    }

    private fun failure(e: Throwable, hint: String = "") {
        capture = null
        controls(false)
        Log.e(TAG, "Take failed", e)
        status.text = listOfNotNull(e.localizedMessage, hint.takeIf { it.isNotEmpty() }).joinToString(" · ")
    }

    override fun onStop() {
        capture?.stopping = true
        super.onStop()
    }

    override fun onDestroy() {
        closed = true
        capture?.stopping = true
        super.onDestroy()
    }
}
