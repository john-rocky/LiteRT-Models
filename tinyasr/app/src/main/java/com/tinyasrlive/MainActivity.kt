package com.tinyasrlive

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.text.Spannable
import android.text.SpannableStringBuilder
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.*
import java.net.UnknownHostException
import java.util.Locale
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

class MainActivity : Activity() {
    private val languages by lazy { Models.languages(this) }
    private val settings by lazy { getSharedPreferences("settings", MODE_PRIVATE) }
    private val language get() = languages[choice.selectedItemPosition]

    private lateinit var choice: Spinner
    private lateinit var status: TextView
    private lateinit var play: Button
    private lateinit var page: ScrollView
    private lateinit var words: TextView
    private lateinit var go: Button
    private lateinit var file: Button
    private lateinit var share: Button

    private var asr: TinyAsr? = null // the worker thread owns it
    private var loaded: String? = null
    @Volatile private var gpu = true
    @Volatile private var stop = false
    private var active = false
    private var transcript = ""
    private var source: Uri? = null // the recording on the screen; another language reads it again
    private var read: Language? = null // the language it was read in

    /** Where a word stands in the text, and the second at which it is said. */
    private class Spot(val from: Int, val to: Int, val start: Double)

    private val spots = ArrayList<Spot>()
    private var player: MediaPlayer? = null
    private val light = BackgroundColorSpan(LIGHT)
    private var lit: Spot? = null
    private val follow = object : Runnable {
        override fun run() {
            val now = player?.takeIf { it.isPlaying } ?: return
            light(spots.lastOrNull { it.start <= now.currentPosition / 1000.0 })
            words.postDelayed(this, 30)
        }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        gpu = settings.getBoolean("gpu", true)
        val pad = (20 * resources.displayMetrics.density).toInt()
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.WHITE)
            setOnApplyWindowInsetsListener { v, w ->
                v.setPadding(
                    pad + w.systemWindowInsetLeft, pad + w.systemWindowInsetTop,
                    pad + w.systemWindowInsetRight, pad + w.systemWindowInsetBottom
                )
                w
            }
        }
        column.addView(TextView(this).apply { text = "TinyASR"; textSize = 28f; setTextColor(INK) })
        column.addView(TextView(this).apply { text = "Speech to text in over 70 languages, on your phone"; textSize = 16f })

        choice = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, languages)
            val saved = settings.getString("language", null) ?: Locale.getDefault().language
            val at = languages.indexOfFirst { it.code == saved }
            setSelection(if (at >= 0) at else languages.indexOfFirst { it.code == "en" })
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent: AdapterView<*>?) = Unit
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    settings.edit().putString("language", language.code).apply()
                    if (!active) {
                        controls(false)
                        if (language != read) source?.let(::open)
                    }
                }
            }
        }
        column.addView(choice)

        words = TextView(this).apply {
            textSize = 26f
            setTextColor(INK)
            setLineSpacing(0f, 1.2f)
            setTextIsSelectable(true)
        }
        page = ScrollView(this).apply { addView(words) }
        column.addView(page, LinearLayout.LayoutParams(-1, 0, 1f))
        status = TextView(this).apply { textSize = 15f }
        play = Button(this).apply {
            isAllCaps = false
            textSize = 18f
            setOnClickListener { play() }
        }
        column.addView(LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(status, LinearLayout.LayoutParams(0, -2, 1f))
            addView(play)
        })

        val row = LinearLayout(this).also { column.addView(it) }
        fun button(action: () -> Unit) = Button(this).also {
            it.isAllCaps = false
            it.textSize = 18f
            it.setOnClickListener { action() }
            row.addView(it, LinearLayout.LayoutParams(0, -2, 1f))
        }
        go = button { if (active) finishWork() else startWork() }
        file = button {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("audio/*", "video/*"))
            }, 1)
        }
        file.text = "Open file"
        share = button {
            val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, transcript)
            startActivity(Intent.createChooser(send, "Share text"))
        }
        share.text = "Share"

        setContentView(column)
        controls(false)
        if (state == null) receive(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        receive(intent)
    }

    /** A voice message or a video that another app shares with this one or opens in it. */
    private fun receive(intent: Intent) {
        @Suppress("DEPRECATION")
        val uri = when (intent.action) {
            Intent.ACTION_SEND -> intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
            Intent.ACTION_VIEW -> intent.data
            else -> null
        } ?: return
        if (active) status.text = "Tap Stop, then share the file again." else open(uri)
    }

    /** Turns a file into text, now or right after the download of its language. */
    private fun open(uri: Uri) {
        silence()
        source = uri
        read = null
        if (!Models.ready(Models.root(this), language.pack, gpu)) {
            status.text = "Tap Download once for ${language.name}. Then the file becomes text."
            return
        }
        stop = false
        val chosen = language
        read = chosen
        controls(true)
        run(chosen) { transcribe(it, chosen, uri) }
    }

    private fun controls(running: Boolean) {
        active = running
        val ready = Models.ready(Models.root(this), language.pack, gpu)
        go.isEnabled = true
        go.text = if (running) "Stop" else if (ready) "Listen" else "Download"
        choice.isEnabled = !running
        file.isEnabled = !running && ready
        share.isEnabled = !running && transcript.isNotBlank()
        play.visibility = if (source != null && ready) View.VISIBLE else View.GONE
        playing()
        if (!running) {
            status.text = if (ready) "Ready. Works without a network."
            else "Download ${Models.bytes(language.pack, gpu) / 1000000} MB once for ${language.name}."
        }
    }

    private fun finishWork() {
        stop = true
        go.isEnabled = false
    }

    private fun startWork() {
        val ready = Models.ready(Models.root(this), language.pack, gpu)
        if (ready && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
            return
        }
        stop = false
        val chosen = language
        silence()
        if (ready) source = null
        controls(true)
        if (ready) {
            run(chosen) { capture(Live(it, chosen.index)) }
        } else download(chosen)
    }

    override fun onRequestPermissionsResult(code: Int, permissions: Array<String>, results: IntArray) {
        if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) startWork()
        else status.text = "The app needs the microphone to hear you."
    }

    private fun end(message: String?) = runOnUiThread {
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        controls(false)
        if (message != null) status.text = message
        else if (read == null && !isDestroyed) source?.let(::open) // the download is over
    }

    private fun download(chosen: Language) = worker.execute {
        val message = try {
            Models.download(Models.root(this), chosen.pack, gpu, { stop }) { n ->
                runOnUiThread { status.text = "Downloading $n%" }
            }
            if (stop) "Download paused." else null
        } catch (e: UnknownHostException) {
            "Download stopped: no connection to the network."
        } catch (e: Exception) {
            "Download stopped: ${e.message}"
        }
        end(message)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data ?: return
        if (resultCode == RESULT_OK && !active) open(uri)
    }

    /** Opens the model of a language on the worker thread and gives it to [work], which returns a last message. */
    private fun run(chosen: Language, work: (TinyAsr) -> String?) {
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        transcript = ""
        spots.clear()
        lit = null
        words.text = ""
        status.text = "Preparing ${chosen.name}…"
        worker.execute {
            val message = try {
                val model = model(chosen.pack)
                if (model == null) {
                    runOnUiThread { read = null } // a shared file is read after that download
                    "This phone's GPU cannot run the model. Tap Download for the CPU files."
                } else work(model)
            } catch (e: Throwable) {
                "Could not go on: ${e.message}"
            }
            end(message)
        }
    }

    /** The model of this pack, or null after a change to the CPU whose files are not here yet. */
    private fun model(pack: Pack): TinyAsr? {
        if (loaded == pack.name) return asr
        asr?.close()
        asr = null
        loaded = null
        val root = Models.root(this)
        val dir = root.resolve(pack.name)
        if (gpu) {
            try {
                asr = TinyAsr(dir, true, cacheDir.resolve("gpu"))
            } catch (e: Throwable) {
                gpu = false
                settings.edit().putBoolean("gpu", false).apply()
                if (!Models.ready(root, pack, false)) return null
            }
        }
        if (asr == null) asr = TinyAsr(dir, false)
        loaded = pack.name
        return asr
    }

    private fun transcribe(model: TinyAsr, chosen: Language, uri: Uri): String {
        runOnUiThread { status.text = "Reading the file…" }
        val start = System.nanoTime()
        var heard = 0
        var empty = true
        fun took() = String.format(Locale.US, "%.1f s · %s", (System.nanoTime() - start) / 1e9, if (gpu) "GPU" else "CPU")
        SoundFile(this, uri).use { sound ->
            Recording.transcribe(model, chosen.index, sound, { stop }) { part, at ->
                heard = at.toInt()
                empty = empty && part.all { it.text.isBlank() }
                val whole = if (sound.seconds > at) " of ${sound.seconds.toInt()}" else ""
                val line = "$heard$whole s of sound in ${took()}"
                runOnUiThread {
                    for (word in part) {
                        val text = if (transcript.isEmpty()) word.text.trimStart() else word.text
                        transcript += text
                        spots += Spot(transcript.length - text.trimStart().length, transcript.length, word.start)
                    }
                    words.setText(transcript, TextView.BufferType.SPANNABLE)
                    if (player == null) page.post { page.fullScroll(View.FOCUS_DOWN) }
                    status.text = line
                }
            }
        }
        return if (stop) "Stopped" else if (empty) "No words in ${chosen.name}. Is it another language?" else "$heard s of sound in ${took()}"
    }

    /** Plays the recording on the screen, or pauses it. The word that is heard lights up. */
    private fun play() {
        val now = player
        if (now != null) {
            if (now.isPlaying) now.pause() else now.start()
            return playing()
        }
        try {
            player = MediaPlayer().apply {
                setDataSource(this@MainActivity, source ?: return)
                setOnPreparedListener {
                    it.start()
                    playing()
                }
                setOnCompletionListener { silence() }
                setOnErrorListener { _, _, _ ->
                    silence()
                    true
                }
                prepareAsync()
            }
        } catch (e: Exception) {
            silence()
            status.text = "Could not play it: ${e.message}"
        }
    }

    private fun playing() {
        play.text = if (player?.isPlaying == true) "Pause" else "Play"
        words.removeCallbacks(follow)
        words.post(follow)
    }

    private fun silence() {
        player?.release()
        player = null
        light(null)
        playing()
    }

    private fun light(spot: Spot?) {
        val text = words.text as? Spannable ?: return
        val shown = text.getSpanStart(light) >= 0 // new text comes without the light
        if (spot === lit && shown == (spot != null)) return
        val before = lit
        lit = spot
        text.removeSpan(light)
        if (spot == null || spot.to > text.length) return
        text.setSpan(light, spot.from, spot.to, 0)
        val layout = words.layout ?: return
        fun top(s: Spot) = layout.getLineTop(layout.getLineForOffset(s.from)) - page.scrollY
        if (before != null && top(before) !in -page.height / 4..page.height) return // the reader is looking at another part
        if (top(spot) !in 0..page.height / 2) page.smoothScrollBy(0, top(spot) - page.height / 5)
    }

    private fun capture(live: Live): String? {
        val mono = AudioFormat.CHANNEL_IN_MONO
        val pcm = AudioFormat.ENCODING_PCM_16BIT
        val room = maxOf(2 * Mel.RATE, AudioRecord.getMinBufferSize(Mel.RATE, mono, pcm))
        val record = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, Mel.RATE, mono, pcm, room)
        check(record.state == AudioRecord.STATE_INITIALIZED) { "the microphone is busy." }
        val blocks = LinkedBlockingQueue<FloatArray>()
        try {
            record.startRecording()
            val reader = thread(name = "Microphone") {
                val block = ShortArray(Mel.RATE / 25)
                while (!stop) {
                    val n = record.read(block, 0, block.size)
                    if (n <= 0) break
                    blocks.add(FloatArray(n) { block[it] / 32768f })
                }
            }
            runOnUiThread { status.text = "Listening" }
            var new = 0
            while (reader.isAlive || blocks.isNotEmpty()) {
                var block: FloatArray? = blocks.poll(50, TimeUnit.MILLISECONDS)
                while (block != null) { // everything that came in while the model was running
                    live.add(block)
                    new += block.size
                    block = blocks.poll()
                }
                if (new < Live.STEP) continue
                new = 0
                val start = System.nanoTime()
                live.hear()
                show(live, (System.nanoTime() - start) / 1000000)
            }
            live.finish()
            show(live, null)
            return null
        } finally {
            stop = true
            record.release()
        }
    }

    private fun show(live: Live, ms: Long?) {
        val fixed = live.done
        val draft = live.draft
        runOnUiThread {
            transcript = (fixed + draft).trim()
            words.text = SpannableStringBuilder(transcript).apply {
                setSpan(ForegroundColorSpan(DRAFT), minOf(fixed.length, length), length, 0)
            }
            page.post { page.fullScroll(View.FOCUS_DOWN) }
            if (ms != null) status.text = "Listening · text in $ms ms · ${if (gpu) "GPU" else "CPU"}"
        }
    }

    override fun onStop() {
        stop = true
        player?.takeIf { it.isPlaying }?.pause()
        playing()
        super.onStop()
    }

    override fun onDestroy() {
        stop = true
        player?.release()
        player = null
        worker.execute {
            asr?.close()
            asr = null
            loaded = null
        }
        super.onDestroy()
    }

    private companion object {
        val INK = Color.rgb(20, 24, 32)
        val DRAFT = Color.rgb(130, 138, 150)
        val LIGHT = Color.rgb(255, 226, 90)
    }
}
