package com.fluidspeech.demo

import android.app.Activity
import android.app.AlertDialog
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.media.AudioManager
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Log
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import org.json.JSONObject

class MainActivity : Activity() {
    private val executor = Executors.newSingleThreadExecutor()
    private val recordingIO = Executors.newSingleThreadExecutor()
    private var selection = 0L
    private lateinit var models: Models
    private lateinit var screen: LectureScreen
    private val clock =
        SilentClock({ screen.clockAt(it) }) {
            if (!busy) window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    private var selectedBackend = "auto"
    private var pendingQuery: String? = null
    private var pendingSilent = false
    private var busy = false
    private var lastFile = ""
    private var lastSamples = 0L
    private val tag = "FluidSpeech"

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.setDecorFitsSystemWindows(false)
        window.setSoftInputMode(
            WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE or
                WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN
        )
        models = Models(this)
        selectedBackend = getPreferences(MODE_PRIVATE).getString("backend", "auto") ?: "auto"
        screen =
            LectureScreen(this, ::pick, ::settings) { word ->
                Log.i(tag, "hit offset=${word.start} sample=${word.sample}")
                clock.seek(word.sample)
            }
        screen.setOnApplyWindowInsetsListener { _, insets ->
            val bars =
                insets.getInsets(
                    WindowInsets.Type.systemBars() or
                        WindowInsets.Type.displayCutout() or
                        WindowInsets.Type.ime()
                )
            screen.paddingForBars(
                bars.left,
                bars.top,
                bars.right,
                bars.bottom,
                insets.isVisible(WindowInsets.Type.ime()),
            )
            insets
        }
        setContentView(screen)
        window.insetsController?.apply {
            show(WindowInsets.Type.statusBars())
            setSystemBarsAppearance(
                0,
                WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                    WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
            )
        }
        if (!handleIntent(intent)) {
            val launch = selection
            executor.execute {
                try {
                    models.prepare(models.available.first()) { message ->
                        ui {
                            if (selection == launch && !busy && !screen.complete)
                                screen.status(message)
                        }
                    }
                    ui {
                        if (selection == launch && !busy && !screen.complete)
                            screen.status("Ready for on-device transcription")
                    }
                } catch (e: Exception) {
                    ui {
                        if (selection == launch && !busy && !screen.complete)
                            screen.status(e.message ?: "Download failed")
                    }
                }
            }
        }
    }

    private fun ui(block: () -> Unit) = runOnUiThread { if (!isDestroyed && !isFinishing) block() }

    private fun pick() {
        if (!busy)
            startActivityForResult(
                Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("audio/*"),
                1,
            )
    }

    private fun settings() {
        val modes = listOf("auto") + models.available
        val alert = AlertDialog.Builder(this).setTitle("Recording settings")
        if (!busy) {
            alert
                .setSingleChoiceItems(
                    modes.map { it.uppercase(Locale.ROOT) }.toTypedArray(),
                    modes.indexOf(selectedBackend),
                ) { _, i ->
                    selectedBackend = modes[i]
                    getPreferences(MODE_PRIVATE)
                        .edit()
                        .putString("backend", selectedBackend)
                        .apply()
                }
                .setNeutralButton("Choose recording") { _, _ -> pick() }
        } else alert.setMessage("Transcription in progress")
        alert.setPositiveButton("Done", null).show()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (!handleIntent(intent) && !busy) {
            clock.stop()
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            screen.chooseRecording()
        }
    }

    private fun muted() =
        (getSystemService(Context.AUDIO_SERVICE) as AudioManager).getStreamVolume(
            AudioManager.STREAM_MUSIC
        ) == 0

    @Suppress("DEPRECATION")
    private fun handleIntent(intent: Intent): Boolean {
        selection++
        if (intent.action == Intent.ACTION_SEND) {
            val uri =
                intent.getParcelableExtra<android.os.Parcelable>(Intent.EXTRA_STREAM) as? Uri
                    ?: intent.clipData?.let { if (it.itemCount > 0) it.getItemAt(0).uri else null }
            if (
                intent.type?.startsWith("audio/") == true &&
                    uri?.scheme == ContentResolver.SCHEME_CONTENT
            ) {
                selectRecording(uri, copyStream = true)
            } else if (!busy) screen.fail("Choose an audio file to share")
            return true
        }
        val path = intent.getStringExtra("input")
        val query = intent.getStringExtra("query")
        val silent = intent.getBooleanExtra("silent_play", false)
        val take = intent.getStringExtra("take") ?: ""
        if (silent && !muted()) {
            if (!busy) screen.fail("Set media volume to zero for a silent take")
            Log.e(tag, "failed take=$take · media volume must be zero")
            return true
        }
        if (path != null) {
            val file =
                (if (File(path).isAbsolute) File(path) else File(filesDir, path)).canonicalFile
            if (!file.toPath().startsWith(filesDir.canonicalFile.toPath()) || !file.isFile) {
                if (!busy) screen.fail("Choose a file in the app’s files directory")
                Log.e(tag, "failed take=$take · invalid input")
                return true
            }
            val uri = Uri.fromFile(file)
            val backend = intent.getStringExtra("backend") ?: "auto"
            if (intent.getBooleanExtra("autostart", false)) {
                start(uri, backend, file.name, take, silent, query)
            } else {
                selectRecording(uri, backend = backend, take = take, silent = silent, query = query)
            }
            return true
        }
        if (query != null) {
            if (busy) {
                pendingQuery = query
                pendingSilent = pendingSilent || silent
            } else {
                if (!screen.complete) restoreTranscript()
                if (silent && lastFile.isNotBlank() && screen.complete) {
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    clock.start(lastFile, lastSamples)
                }
                screen.queueQuery(query)
            }
            return true
        }
        return false
    }

    @Deprecated("Framework document picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 1 && resultCode == RESULT_OK) data?.data?.let { selectRecording(it) }
    }

    private fun selectRecording(
        uri: Uri,
        copyStream: Boolean = false,
        backend: String? = null,
        take: String = "",
        silent: Boolean = false,
        query: String? = null,
    ) {
        if (busy) {
            screen.status("Transcription in progress")
            return
        }
        val current = ++selection
        clock.stop()
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        screen.chooseRecording("Opening recording…")
        recordingIO.execute {
            var imported: File? = null
            try {
                val name =
                    if (uri.scheme == ContentResolver.SCHEME_FILE) {
                        File(requireNotNull(uri.path)).name
                    } else {
                        contentResolver
                            .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                            ?.use { if (it.moveToFirst()) it.getString(0) else null } ?: "Recording"
                    }
                val source =
                    if (copyStream) {
                        val folder = File(filesDir, "recordings").apply { mkdirs() }
                        val file = File.createTempFile("audio-", null, folder)
                        imported = file
                        requireNotNull(contentResolver.openInputStream(uri)).use { input ->
                            file.outputStream().use { output -> input.copyTo(output) }
                        }
                        Uri.fromFile(file)
                    } else uri
                val length = durationOf(source)
                runOnUiThread {
                    if (isDestroyed || isFinishing || selection != current) imported?.delete()
                    else
                        screen.ready(name, length) {
                            if (silent && !muted()) {
                                screen.fail("Set media volume to zero for a silent take")
                                Log.e(tag, "failed take=$take · media volume must be zero")
                            } else
                                start(source, backend ?: selectedBackend, name, take, silent, query)
                        }
                }
            } catch (e: Exception) {
                imported?.delete()
                ui {
                    if (selection == current) screen.fail(e.message ?: "Could not open recording")
                }
            }
        }
    }

    private fun restoreTranscript() {
        val record = File(filesDir, "take.json")
        if (!record.exists()) return
        try {
            val data = JSONObject(record.readText())
            val list = data.getJSONArray("word_offsets_utf16_and_sample")
            val words =
                (0 until list.length()).map { i ->
                    list.getJSONArray(i).let { Word(it.getInt(0), it.getInt(1), it.getLong(2)) }
                }
            val audio = data.getDouble("audio_seconds")
            lastFile =
                data.optString("source_path", "").ifEmpty {
                    // The original take record stored only the basename. Resolve the owner's
                    // two input locations when they identify a single private file.
                    val name = File(data.optString("input")).name
                    listOf(File(filesDir, name), File(File(filesDir, "fixtures"), name))
                        .filter { it.isFile }
                        .singleOrNull()
                        ?.canonicalPath
                        .orEmpty()
                }
            lastSamples = Math.round(audio * 16000)
            screen.begin(data.optString("input", "Recording"), audio)
            screen.finish(
                data.getString("transcript"),
                words,
                audio,
                data.getDouble("elapsed_ms"),
                data.getDouble("x_real_time"),
                label(data.getString("backend")),
                false,
            )
        } catch (e: Exception) {
            screen.fail(e.message ?: "Could not read previous take")
        }
    }

    private fun label(backend: String) = "on the phone’s " + backend.uppercase(Locale.ROOT)

    private fun durationOf(uri: Uri): Double? =
        runCatching {
                MediaMetadataRetriever().use {
                    it.setDataSource(this, uri)
                    it.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                        ?.toLongOrNull()
                        ?.div(1000.0)
                }
            }
            .getOrNull()

    private fun start(
        uri: Uri,
        requested: String,
        name: String,
        take: String,
        silent: Boolean,
        query: String?,
    ) {
        if (busy || (requested != "auto" && requested !in models.available)) {
            if (busy) screen.status("Transcription in progress")
            else screen.fail("Backend unavailable on this device")
            Log.e(tag, "failed take=$take · busy or unavailable backend")
            return
        }
        busy = true
        clock.stop()
        pendingQuery = query
        pendingSilent = silent
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        screen.begin(name, null)
        executor.execute {
            try {
                val total = durationOf(uri)
                val order = if (requested == "auto") models.available else listOf(requested)
                for (accel in order) {
                    try {
                        ui { screen.begin(name, total) }
                        models.prepare(accel) { message -> ui { screen.status(message) } }
                        ui { screen.status("Opening ${accel.uppercase(Locale.ROOT)} encoder") }
                        openAudio(this, uri).use { input ->
                            val text = Transcript(File(models.directory, "tokenizer.json"))
                            val job =
                                Transcription(input, text) { running ->
                                    check(!Thread.currentThread().isInterrupted) {
                                        "Transcription interrupted"
                                    }
                                    val snapshot = text.text
                                    val index = text.words.toList()
                                    val audio = running.audioSeconds
                                    val ms = running.elapsedMs
                                    ui { screen.progress(snapshot, index, audio, ms) }
                                }
                            ui { screen.timingStarted() }
                            job.run(models.directory, applicationInfo.nativeLibraryDir, accel)
                            val path = if (uri.scheme == "file") uri.path.orEmpty() else ""
                            val body = text.text
                            val index = text.words.toList()
                            val record =
                                job.record()
                                    .put("input", name)
                                    .put("take", take)
                                    .put("transcript", body)
                                    .put("status", job.status())
                                    .put("source_path", path)
                            writeResult("transcript.txt", body)
                            writeResult("take.json", record.toString())
                            ui {
                                lastFile = path
                                lastSamples = job.samples
                                screen.finish(
                                    body,
                                    index,
                                    job.audioSeconds,
                                    job.elapsedMs,
                                    job.speed,
                                    label(accel),
                                )
                                if (pendingSilent && path.isNotBlank())
                                    clock.start(path, job.samples)
                                pendingQuery?.let(screen::queueQuery)
                                pendingQuery = null
                                busy = false
                                if (!pendingSilent)
                                    window.clearFlags(
                                        WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
                                    )
                            }
                            logChunks("transcript", body)
                            logChunks("record", record.toString())
                            Log.i(
                                tag,
                                "done backend=$accel tokens=${job.tokens.length()} take=$take",
                            )
                        }
                        break
                    } catch (e: Exception) {
                        if (accel == order.last() || Thread.currentThread().isInterrupted) throw e
                        Log.i(tag, "$accel unavailable: ${e.message}")
                    }
                }
            } catch (e: Exception) {
                Log.e(tag, "failed take=$take", e)
                ui {
                    busy = false
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    screen.fail(e.message ?: "Transcription failed")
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

    override fun onDestroy() {
        clock.stop()
        recordingIO.shutdownNow()
        executor.shutdownNow()
        super.onDestroy()
    }
}
