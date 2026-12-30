package com.pockettts

import android.app.Activity
import android.content.Intent
import android.media.*
import android.os.Build
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.widget.*
import androidx.core.content.FileProvider
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.*

class MainActivity : Activity() {
    private val dir by lazy { File(requireNotNull(getExternalFilesDir(null)), Models.FOLDER) }
    private val wav by lazy {
        File(cacheDir, "speech/voice.wav").also { it.parentFile!!.mkdirs() }
    }

    private var engine: PocketTts? = null
    private lateinit var input: EditText
    private lateinit var voice: Spinner
    private lateinit var status: TextView
    private lateinit var wave: WaveformView
    private lateinit var go: Button
    private lateinit var stop: Button
    private lateinit var save: Button
    private lateinit var share: Button
    @Volatile private var cancel = false
    private var active = false
    private var recorded = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)

        val column = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val pad = (20 * resources.displayMetrics.density).toInt()
        val scroll = ScrollView(this).apply {
            addView(column)
            setOnApplyWindowInsetsListener { v, w ->
                v.setPadding(
                    pad + w.systemWindowInsetLeft,
                    pad + w.systemWindowInsetTop,
                    pad + w.systemWindowInsetRight,
                    pad + w.systemWindowInsetBottom
                )
                w
            }
        }

        fun label(s: String, size: Float) = TextView(this).also {
            it.text = s
            it.textSize = size
            column.addView(it)
        }

        fun row() = LinearLayout(this).also { column.addView(it) }

        fun LinearLayout.button(s: String, action: () -> Unit) =
            Button(this@MainActivity).also {
                it.text = s
                it.isAllCaps = false
                it.setOnClickListener { action() }
                addView(it, LinearLayout.LayoutParams(0, -2, 1f))
            }

        label("Pocket TTS", 28f)
        label("English speech on your phone", 16f)

        input = EditText(this).apply {
            minLines = 4
            hint = "Enter text"
            setText("Hello! Here is how my voice sounds.")
        }
        column.addView(input)

        label("Voice", 16f)
        voice = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                PocketTts.VOICES
            )
            setSelection(PocketTts.VOICES.indexOf("caro_davy"))
        }
        column.addView(voice)

        val actions = row()
        go = actions.button("") { startWork() }
        stop = actions.button("Stop") {
            cancel = true
            stop.isEnabled = false
            status.text = "Stopping…"
        }

        status = label(
            if (Models.ready(dir)) "Ready"
            else "Download 221 MB once to use all seven voices offline.",
            16f
        )

        wave = WaveformView(this)
        column.addView(wave, -1, 5 * pad)

        // A sound belongs to the text it was made from: new text, empty screen.
        input.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) {
                if (active || !recorded) return
                recorded = false
                wave.clear()
                status.text = "Ready"
                controls(false)
            }
        })

        val exports = row()
        save = exports.button("Save WAV") {
            startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "audio/wav"
                putExtra(Intent.EXTRA_TITLE, "voice.wav")
            }, 1)
        }

        share = exports.button("Share WAV") {
            val uri = FileProvider.getUriForFile(this, "$packageName.files", wav)
            startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = "audio/wav"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, "Share speech"))
        }

        setContentView(scroll)
        controls(false)
        warmUp()
    }

    /** Opens the files and makes one piece of sound that nobody hears, so that the first tap on Speak does not wait. */
    private fun warmUp() {
        if (!Models.ready(dir)) return
        worker.execute {
            runCatching {
                if (engine == null) engine = PocketTts(dir, cacheDir = cacheDir).also { it.speak("Hi.") { false } }
            }
        }
    }

    private fun controls(running: Boolean) {
        active = running
        val ready = Models.ready(dir)
        go.text = if (ready) "Speak" else "Download"
        stop.text = if (ready) "Stop" else "Cancel"
        stop.isEnabled = running
        go.isEnabled = !running
        input.isEnabled = !running
        voice.isEnabled = !running
        save.isEnabled = !running && recorded
        share.isEnabled = save.isEnabled
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 1 || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        worker.execute {
            val ok = runCatching {
                requireNotNull(contentResolver.openOutputStream(uri)).use { out ->
                    wav.inputStream().use { it.copyTo(out) }
                }
            }.isSuccess
            runOnUiThread {
                status.text = if (ok) "Saved WAV." else "Could not save this file."
            }
        }
    }

    private fun startWork() {
        val text = input.text.toString()
        val name = voice.selectedItem.toString()
        val download = !Models.ready(dir)

        if (!download && text.isBlank()) {
            input.error = "Enter some text."
            return
        }

        recorded = false
        cancel = false
        controls(true)
        wave.clear()
        status.text = if (download) "Starting download…" else "Preparing speech…"
        val start = System.nanoTime()

        worker.execute {
            var success = false
            val message = try {
                if (download) {
                    Models.download(dir, { cancel }) { n ->
                        runOnUiThread {
                            if (!cancel) status.text = "Downloading $n%"
                        }
                    }
                    if (cancel) "Download paused. Tap Download to resume." else "Ready"
                } else {
                    val tts = engine ?: PocketTts(dir, cacheDir = cacheDir).also { engine = it }

                    if (cancel) "Stopped" else {
                        val player = Player()
                        val result = Wav(wav).use { writer ->
                            val reader = thread(name = "Playback") {
                                try {
                                    player.play(start)
                                } catch (e: Throwable) {
                                    player.failure = e
                                    cancel = true
                                }
                            }

                            try {
                                tts.speak(text, name) { piece ->
                                    if (!cancel) {
                                        writer.append(piece)
                                        player.available += piece.size
                                        runOnUiThread { wave.add(piece) }
                                    }
                                    !cancel
                                }.also { r ->
                                    player.finished = true
                                    player.first?.let { ms ->
                                        runOnUiThread { status.text = line(ms, r) }
                                    }
                                }
                            } finally {
                                if (!player.finished) cancel = true
                                reader.join()
                            }
                        }

                        player.failure?.let { throw it }
                        success = !cancel && result.seconds > 0
                        if (cancel) "Stopped"
                        else if (!success) "No speech."
                        else line(requireNotNull(player.first), result)
                    }
                }
            } catch (e: Throwable) {
                if (download && cancel) "Download paused."
                else "Could not finish. ${e.message.orEmpty()}"
            }

            runOnUiThread {
                recorded = success
                status.text = message
                controls(false)
                if (download) warmUp()
            }
        }
    }

    private fun line(ms: Long, r: PocketTts.Result) = String.format(
        Locale.US,
        "First sound after %d ms · %.1f s of speech in %.1f s · CPU",
        ms,
        r.seconds,
        r.totalMs / 1000
    )

    private inner class Player {
        @Volatile var available = 0
        @Volatile var finished = false
        @Volatile var first: Long? = null
        var failure: Throwable? = null

        fun play(start: Long) {
            val manager = getSystemService(AudioManager::class.java)!!
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setAudioAttributes(attrs)
                .setOnAudioFocusChangeListener { if (it < 0) cancel = true }
                .build()

            check(manager.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                "Audio is busy."
            }

            try {
                val mono = AudioFormat.CHANNEL_OUT_MONO
                val pcm = AudioFormat.ENCODING_PCM_16BIT
                val track = AudioTrack.Builder()
                    .setAudioAttributes(attrs)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setAudioFormat(AudioFormat.Builder()
                        .setSampleRate(24000)
                        .setChannelMask(mono)
                        .setEncoding(pcm)
                        .build())
                    .setBufferSizeInBytes(max(3072, AudioTrack.getMinBufferSize(24000, mono, pcm)))
                    .build()

                try {
                    if (Build.VERSION.SDK_INT >= 31) track.setStartThresholdInFrames(1)

                    RandomAccessFile(wav, "r").use { stream ->
                        stream.seek(44)
                        val buf = ByteBuffer.allocate(3840).order(ByteOrder.LITTLE_ENDIAN)
                        val data = ShortArray(1920)
                        var sent = 0
                        var end = 0
                        var begin = 0
                        val silence = ShortArray(480)
                        var padding = 0

                        while (!cancel) {
                            val played = track.playbackHeadPosition
                            if (played > 0 && first == null) {
                                val ms = (System.nanoTime() - start) / 1000000
                                first = ms
                                runOnUiThread {
                                    status.text = "First sound after $ms ms · CPU"
                                }
                            }

                            val done = finished
                            val total = available

                            if (sent == end) {
                                if (done && played >= total) break

                                // Hold just the final 5 ms for a possible fade.
                                val n = min(1920, total - sent - if (done) 0 else 120)
                                if (n <= 0) {
                                    if (done && padding < track.bufferSizeInFrames) {
                                        val pad = track.write(
                                            silence, 0, silence.size, AudioTrack.WRITE_NON_BLOCKING
                                        )
                                        check(pad >= 0)
                                        padding += pad
                                    }
                                    Thread.sleep(3)
                                    continue
                                }

                                stream.readFully(buf.array(), 0, 2 * n)
                                buf.asShortBuffer().get(data, 0, n)
                                for (i in 0 until n) {
                                    val at = sent + i
                                    val gain = min(120, min(at, if (done) total - 1 - at else 120))
                                    data[i] = (data[i] * gain / 120).toShort()
                                }

                                begin = sent
                                end += n
                            }

                            val count = min(480, end - sent)
                            val written = track.write(
                                data, sent - begin, count, AudioTrack.WRITE_NON_BLOCKING
                            )
                            check(written >= 0) { "Audio output stopped." }
                            if (written == 0) Thread.sleep(3)
                            else if (sent == 0) track.play()
                            sent += written
                        }
                    }

                    if (cancel) for (i in 4 downTo 0) {
                        track.setVolume(i / 5f)
                        Thread.sleep(3)
                    }
                } finally {
                    track.release()
                }
            } finally {
                manager.abandonAudioFocusRequest(focus)
            }
        }
    }

    override fun onStop() {
        if (active) cancel = true
        super.onStop()
    }

    override fun onDestroy() {
        cancel = true
        worker.execute { engine?.close() }
        super.onDestroy()
    }
}
