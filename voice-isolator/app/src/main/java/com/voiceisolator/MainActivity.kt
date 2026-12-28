package com.voiceisolator

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentResolver
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.media.*
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.OpenableColumns
import android.util.Log
import android.view.WindowInsets
import android.view.WindowInsetsController
import androidx.core.os.BundleCompat
import androidx.core.content.IntentCompat
import androidx.core.content.FileProvider
import com.voiceisolator.host.Audio
import com.voiceisolator.host.Host
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

class MainActivity : Activity() {
    private lateinit var scene: StudioScreen
    private var take = TakeMode(false, false)
    private var visible = false
    // Only the graph returned by Engine.prepare authorizes inference. The saved
    // backend describes a past result, and the launch flags are not a job queue.
    private var graph: Engine.Graph? = null
    private var preparation: String? = null
    private var isolationQueued = false
    private var launchOptionsCleared = false
    private val resultAccessible get() = hasResult && (!busy || preparation != null)
    private var seconds = 0.0
    private var elapsedMs = 0.0
    private var backend = ""
    private var takeId: UUID? = null
    private var exportId: UUID? = null
    private var exportRequest = 0
    private val hasResult get() = backend.isNotEmpty()
    private var busy = false
    private var pending: (() -> Unit)? = null
    private var pendingLaunch: Intent? = null
    // Before Original has a UUID, retain just the input being opened.
    private var openingSource: Bundle? = null
    @Volatile private var recording = false
    private lateinit var playback: Playback
    private val tag = "VoiceIsolator"
    private fun hideTimingFor(intent: Intent): Boolean {
        val key = "hide_timing"
        val prefs = getPreferences(MODE_PRIVATE)
        if (!intent.hasExtra(key)) return prefs.getBoolean(key, false)
        val hide = intent.getBooleanExtra(key, false)
        val edit = prefs.edit()
        if (hide) edit.putBoolean(key, true) else edit.remove(key)
        edit.apply()
        return hide
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.setDecorFitsSystemWindows(false)
        window.statusBarColor = android.graphics.Color.TRANSPARENT
        window.navigationBarColor = android.graphics.Color.TRANSPARENT
        window.isStatusBarContrastEnforced = false
        window.isNavigationBarContrastEnforced = false
        window.decorView.windowInsetsController?.apply {
            show(WindowInsets.Type.statusBars())
            setSystemBarsAppearance(0,WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS)
        }
        scene = StudioScreen(this)
        scene.hideTiming = state?.getBoolean("hideTiming") ?: hideTimingFor(intent)
        playback = Playback(scene, scene::playhead, ::update)
        scene.setOnApplyWindowInsetsListener { view, insets ->
            val bars=insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            view.setPadding(bars.left,bars.top,bars.right,bars.bottom)
            insets
        }
        scene.onMenu = ::showOptions
        scene.onAction = {
            when {
                recording -> toggleRecord()
                resultAccessible -> sendVoice()
                preparation != null -> {
                    isolationQueued = true
                    showPreparation(requireNotNull(preparation))
                }
                busy -> Unit
                takeId == null -> restoreOpening(openingSource, isolationQueued)
                graph == null -> {
                    scene.idle()
                    prepareInput(requireNotNull(takeId))
                }
                else -> startIsolation()
            }
        }
        scene.onListen = { track ->
            val id = takeId
            if (id != null && (resultAccessible || (!busy && track == Track.ORIGINAL))) {
                playback.toggle(take, track, TakeFiles(filesDir, id).file(track), seconds)
            }
        }
        setContentView(scene)
        exportId = state?.getString("exportId")?.let(UUID::fromString)
        exportRequest = state?.getInt("exportRequest") ?: 0
        val id = state?.getString("takeId")?.let(UUID::fromString)
        val launch = state?.let { BundleCompat.getParcelable(it, "pendingLaunch", Intent::class.java) }
        when {
            launch != null -> openLaunch(launch)
            id != null -> restoreTake(id, state)
            state != null -> restoreOpening(state.getBundle("openingSource"), state.getBoolean("isolationQueued"))
            else -> loadIntent(intent)
        }
    }

    private fun restoreOpening(source: Bundle?, queued: Boolean) {
        // An interrupted microphone recording cannot be reopened. Never replay a previous launch.
        if (source == null) return loadExample(examples.first())
        val example = examples.find { it.name == source.getString("example") }
        val uri = BundleCompat.getParcelable(source, "picked", Uri::class.java)
        when {
            example != null -> loadExample(example)
            uri != null -> loadPicked(uri)
            else -> {
                val launch = requireNotNull(BundleCompat.getParcelable(source, "launch", Intent::class.java))
                setIntent(launch)
                loadIntent(launch)
            }
        }
        if (queued) {
            isolationQueued = true
            preparation?.let(::showPreparation)
        }
    }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        out.putString("exportId", exportId?.toString())
        out.putInt("exportRequest", exportRequest)
        out.putString("takeId", takeId?.toString())
        out.putBoolean("hideTiming", scene.hideTiming)
        out.putDouble("seconds", seconds)
        out.putDouble("elapsedMs", elapsedMs)
        out.putString("backend", backend)
        out.putParcelable("pendingLaunch", pendingLaunch)
        if (pendingLaunch == null) openingSource?.let { out.putBundle("openingSource", it) }
        out.putBoolean("isolationQueued", isolationQueued)
        out.putBoolean("launchOptionsCleared", launchOptionsCleared)
    }

    private fun restoreTake(id: UUID, state: Bundle) {
        takeId = id
        seconds = state.getDouble("seconds")
        elapsedMs = state.getDouble("elapsedMs")
        backend = state.getString("backend").orEmpty()
        isolationQueued = state.getBoolean("isolationQueued")
        launchOptionsCleared = state.getBoolean("launchOptionsCleared")
        work("Opening recording…", opening = true) {
            val files = TakeFiles(filesDir, id)
            if (!files.original.isFile) {
                runOnUiThread { if (!isDestroyed) clearInput() }
                error("This take is no longer available.")
            }
            files.recover()
            val source = files.source()
            val done = hasResult && files.record.isFile && files.voice.isFile && files.removed.isFile
            val preview = if (done) null else Spectrogram.render(Audio.read(files.original).mono)
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                if (!launchOptionsCleared) {
                    take = TakeMode(source.getBoolean("autostart"), source.getBoolean("silent_play"))
                    scene.sampleLabel(source.optString("label"))
                }
                val display = source.getString("display")
                if (done) {
                    scene.showSource(display, null, id, seconds)
                    scene.result(elapsedMs, backend, animated = false)
                    prepareInput(id)
                } else if (hasResult) {
                    // Do not start setup over a missing-source error from a returning picker.
                    clearResult()
                    scene.showSource(display, preview, id, seconds)
                    scene.message("The source WAV is no longer available.")
                    busy = false
                    refresh()
                    nextTake()
                } else {
                    previewInput(display, preview, id)
                }
            }
        }
    }

    private fun showOptions() {
        val menuId = takeId
        val actions = linkedMapOf<String, () -> Unit>()
        if (!busy) {
            actions["Pick recording"] = {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).setType("audio/*")
                    .addCategory(Intent.CATEGORY_OPENABLE),1)
            }
            actions["Examples"] = {
                AlertDialog.Builder(this).setTitle("Pick an example").setItems(examples.map { it.label }.toTypedArray()) { _,i ->
                    if (!busy && menuId == takeId) loadExample(examples[i])
                }.show()
            }
            actions["Record"] = { toggleRecord() }
        }
        if (resultAccessible && exportId == null) {
            actions["Save WAV"] = { saveWav(SAVE_VOICE) }
            actions["Save removed WAV"] = { saveWav(SAVE_REMOVED) }
        }
        if (!busy && hasResult && menuId != null) {
            if (graph != null) actions["Isolate again"] = { startIsolation() }
            else actions["Retry setup"] = { prepareInput(menuId) }
        }
        actions["About"] = {
            AlertDialog.Builder(this).setTitle("About Voice Isolator")
                .setMessage(assets.open("credits.txt").bufferedReader().use { it.readText() })
                .setPositiveButton("Close",null).show()
        }
        AlertDialog.Builder(this).setTitle("Recording options").setItems(actions.keys.toTypedArray()) { _,i ->
            // A singleTop launch can change the input under an open dialog.
            val action = actions.entries.elementAt(i)
            if (action.key == "About" || (menuId == takeId && (!busy || resultAccessible))) action.value()
        }.show()
    }

    private companion object {
        const val SAVE_VOICE = 2
        const val SAVE_REMOVED = 4
    }

    private fun saveWav(request: Int) {
        val id = takeId ?: return
        if (exportId != null) return
        exportId = id
        exportRequest = request
        val track = if (request == SAVE_VOICE) Track.VOICE else Track.REMOVED
        startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).setType("audio/wav")
            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, TakeFiles(filesDir, id).file(track).name), request)
    }

    private fun sendVoice() {
        val file = TakeFiles(filesDir, takeId ?: return).voice
        if (!file.isFile) {
            update("The voice WAV is no longer available.")
            return
        }
        val uri = FileProvider.getUriForFile(this,"com.voiceisolator.voice",file)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("audio/wav")
            .putExtra(Intent.EXTRA_STREAM,uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION),"Send voice"))
    }
    private fun refresh() {
        val ready = !busy && graph != null && takeId != null
        val retry = !busy && !hasResult && !ready
        if (recording) scene.utilityAction("Stop recording")
        else if (retry) scene.utilityAction("Retry setup")
        scene.availability(recording || retry || resultAccessible || ready)
    }
    private fun update(message: String) = runOnUiThread {
        if (!isDestroyed) scene.message(preparation?.let { "$it · $message" } ?: message)
    }
    private fun work(message: String, opening: Boolean = false, keepOriginal: Boolean = false, job: () -> Unit) {
        if (!keepOriginal || playback.playing != Track.ORIGINAL) playback.stop()
        busy = true
        if (opening && !hasResult) showPreparation(message) else scene.message(message)
        refresh()
        execute(job = job)
    }

    private fun execute(preserveResult: Boolean = false, job: () -> Unit) {
        Engine.worker.execute {
            try { job() } catch (e: Exception) {
                Log.e(tag,"Failed",e)
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    playback.stop()
                    busy = false
                    preparation = null
                    if (!preserveResult) {
                        clearResult()
                        scene.idle()
                    }
                    val reason = e.message ?: "Failed"
                    scene.message(reason)
                    refresh()
                    nextTake()
                }
            }
        }
    }
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        val hideTiming = hideTimingFor(intent)
        if (intent.isAudioShare() || intent.hasExtra("label") || intent.hasExtra("input") ||
            intent.hasExtra("autostart") || intent.hasExtra("silent_play")) {
            val launch = Intent(intent).putExtra("hide_timing", hideTiming)
            whenIdle(launch) { openLaunch(launch) }
        } else if (pendingLaunch != null) {
            // A timing update must not replace an input already waiting for the worker.
            pendingLaunch?.putExtra("hide_timing", hideTiming)
        } else {
            whenIdle {
                setIntent(intent)
                scene.hideTiming = hideTiming
                playback.stop()
                scene.sampleLabel(null)
                take = TakeMode(false, false)
                launchOptionsCleared = true
            }
        }
    }

    private fun openLaunch(launch: Intent) {
        setIntent(launch)
        scene.hideTiming = launch.getBooleanExtra("hide_timing", false)
        loadIntent(launch)
    }

    // Only the latest new input waits. Keep a pending launch across recreation.
    private fun whenIdle(launch: Intent? = null, action: () -> Unit) {
        if (busy) {
            pendingLaunch = launch
            pending = action
        } else action()
    }

    private fun nextTake() {
        val next = pending ?: return
        pending = null
        pendingLaunch = null
        next()
    }
    private fun Intent.isAudioShare() = action == Intent.ACTION_SEND || action == Intent.ACTION_VIEW

    private fun clearResult() {
        backend = ""
        elapsedMs = 0.0
    }

    private fun clearInput() {
        seconds = 0.0
        takeId = null
        openingSource = null
        graph = null
        preparation = null
        isolationQueued = false
        launchOptionsCleared = false
        take = TakeMode(false, false)
        scene.sampleLabel(null)
        clearResult()
        scene.clearSource()
    }

    private fun loadIntent(intent: Intent) {
        val shared = intent.isAudioShare()
        val path = intent.getStringExtra("input")
        clearInput()
        openingSource = Bundle().apply { putParcelable("launch", intent) }
        take = if (shared) TakeMode(false, false) else TakeMode.from(intent)
        isolationQueued = take.autostart
        val caption = intent.getStringExtra("label")
        scene.sampleLabel(caption)
        work("Opening recording…", opening = true) {
            if (take.blocksPlayer) {
                val audio = requireNotNull(getSystemService(AudioManager::class.java))
                require(audio.getStreamVolume(AudioManager.STREAM_MUSIC) == 0) { "Set media volume to zero for autostart or silent_play" }
            }
            if (shared) {
                val uri = if (intent.action == Intent.ACTION_VIEW) intent.data else
                    IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                        ?: intent.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.uri
                require(uri?.scheme == ContentResolver.SCHEME_CONTENT) { "Share an audio file from its provider." }
                openShared(requireNotNull(uri), caption)
            } else {
                val file = path?.let { File(it).canonicalFile }
                if (file != null) require(file.parentFile == filesDir.canonicalFile) { "The input file must be in the app's files folder" }
                if (file == null) showExample(examples.first(), caption)
                else showInput(loadTake(file), file.path, caption = caption)
            }
        }
    }
    private fun displayName(uri: Uri): String {
        val providerName = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0) else null
        }
        return File(providerName ?: uri.lastPathSegment ?: "Recording").name.ifBlank { "Recording" }
    }

    private fun openShared(uri: Uri, caption: String?) {
        val label = displayName(uri)
        val staging = File.createTempFile("audio-", ".part", cacheDir)
        try {
            requireNotNull(contentResolver.openInputStream(uri)) { "Could not open shared audio." }.use { input ->
                staging.outputStream().use { output -> input.copyTo(output) }
            }
            showInput(loadTake(staging), label, caption = caption)
        } finally {
            staging.delete()
        }
    }

    private fun loadTake(file: File): FloatArray {
        val header = ByteArray(12)
        val isWave = file.inputStream().use { it.read(header) == header.size } &&
            String(header,0,4,Charsets.US_ASCII) == "RIFF" && String(header,8,4,Charsets.US_ASCII) == "WAVE"
        if (isWave) {
            // Preserve exact PCM values for parity, including IEEE float exports.
            val track = try { Audio.read(file) } catch (_: IllegalArgumentException) { null }
            if (track != null) return Audio.resample(track.mono, track.rate)
        }
        return AudioDecoder.decode(this,Uri.fromFile(file))
    }
    private fun exampleTrack(name: String) = assets.open("$name.wav").use { Audio.read(it.readBytes()) }
    private fun showExample(example: Example, caption: String? = null) {
        showInput(exampleTrack(example.name).mono, "${example.name}.wav", example.label, caption)
    }
    private fun loadExample(example: Example) {
        clearInput()
        openingSource = Bundle().apply { putString("example", example.name) }
        work("Opening example…", opening = true) {
            showExample(example)
        }
    }
    private fun previewInput(display: String, preview: Bitmap?, id: UUID) {
        showPreparation("Preparing model…")
        scene.showSource(display, preview, id, seconds) { prepareInput(id) }
    }

    private fun showPreparation(status: String) {
        preparation = status
        scene.message(if (isolationQueued) "$status · Isolation queued" else status)
    }

    private fun prepareInput(id: UUID) {
        if (isDestroyed || id != takeId || graph != null) return
        busy = true
        showPreparation("Preparing model…")
        refresh()
        execute(preserveResult = hasResult) {
            val prepared = Engine.prepare(applicationContext) { status ->
                runOnUiThread { if (!isDestroyed && id == takeId) showPreparation(status) }
            }
            runOnUiThread {
                if (isDestroyed || id != takeId) return@runOnUiThread
                graph = prepared
                preparation = null
                busy = false
                scene.message(when {
                    hasResult -> ""
                    prepared.backend == "GPU" -> "Ready · GPU"
                    else -> "Ready · CPU (8 threads) · GPU unavailable"
                })
                // A newer input supersedes this request. A timing-only intent keeps the take.
                nextTake()
                if (id == takeId && isolationQueued) startIsolation()
                else refresh()
            }
        }
    }

    private fun showInput(x: FloatArray, input: String, display: String = File(input).name, caption: String? = null) {
        require(x.isNotEmpty())
        Audio.checkDuration(x.size.toLong(), Host.rate)
        val duration = x.size.toDouble() / Host.rate
        val preview = Spectrogram.render(x)
        val id = UUID.randomUUID()
        val source = JSONObject().put("input_file", input).put("display", display)
            .put("autostart", take.autostart).put("silent_play", take.silentPlay)
            .put("label", caption)
        TakeFiles(filesDir, id).create(x, source)
        runOnUiThread {
            if (isDestroyed) return@runOnUiThread
            seconds = duration
            takeId = id
            openingSource = null
            previewInput(display, preview, id)
        }
    }
    private fun startIsolation() {
        val id = takeId ?: return
        if (busy) return
        val engine = graph ?: return
        isolationQueued = false
        val output = TakeFiles(filesDir, id)
        val t0 = SystemClock.elapsedRealtimeNanos()
        val silent = take.silentPlay
        val duration = seconds
        val device = if (engine.backend == "GPU") "On-device GPU" else "GPU unavailable · CPU"
        scene.working(t0,device)
        clearResult()
        // The original may play on while its voice is isolated.
        work(device, keepOriginal = true) {
            val x = Audio.read(output.original).mono
            val size = x.size
            val times = JSONArray()
            var total = 0.0
            var column = 0
            val y = Host.enhance(x, { inputs ->
                val begin = SystemClock.elapsedRealtimeNanos()
                engine.run(inputs).also { times.put((SystemClock.elapsedRealtimeNanos()-begin)/1e6) }
            }) { partial, n ->
                if (n == size) total = (SystemClock.elapsedRealtimeNanos()-t0)/1e6
                val end = (n.toLong()*Spectrogram.columns/size).toInt()
                if (end > column) {
                    val start = column
                    val image = Spectrogram.render(partial,start,end)
                    runOnUiThread {
                        scene.picture.replace(start,image)
                        if (n == size) scene.finishTimer(total)
                    }
                    column = end
                }
            }
            val json = JSONObject().put("input_file", output.source().getString("input_file"))
                .put("audio_seconds",duration).put("windows",times.length()).put("graph_ms",times)
                .put("total_ms",total).put("backend",engine.backend)
                .put("voice_file",output.voice.absolutePath).put("removed_file",output.removed.absolutePath)
                .put("silent_play",silent)
            output.stage(y, Audio.removed(x, y).mono)
            runOnUiThread {
                val delay = (scene.picture.revealEnd - SystemClock.uptimeMillis()).coerceAtLeast(0)
                android.os.Handler(mainLooper).postDelayed({
                    if (isDestroyed || takeId != id) return@postDelayed
                    // Draw and start the clock together. Keep actions locked until publication.
                    scene.result(total, engine.backend)
                    refresh()
                    if (silent && visible) {
                        val epoch = playback.silent(output.voice, duration)
                        json.put("play_start_epoch_ms", epoch)
                    }
                    val line = json.toString()
                    execute {
                        output.publish(line)
                        Log.i(tag, line)
                        runOnUiThread {
                            if (!isDestroyed && takeId == id) {
                                elapsedMs = total
                                backend = engine.backend
                                busy = false
                                refresh()
                                nextTake()
                            }
                        }
                    }
                }, delay)
            }
        }
    }
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        super.onActivityResult(request,result,data)
        if (request == SAVE_VOICE || request == SAVE_REMOVED) {
            if (request != exportRequest) return
            val id = exportId ?: return
            exportId = null
            exportRequest = 0
            if (result != RESULT_OK) return
            val uri = data?.data
            val track = if (request == SAVE_VOICE) Track.VOICE else Track.REMOVED
            // A picker can return while the activity is already showing or loading another take.
            Engine.worker.execute {
                val message = try {
                    val file = TakeFiles(filesDir, id).file(track)
                    check(file.isFile && file.length() > 44) { "The source WAV is no longer available." }
                    checkNotNull(uri) { "No destination selected." }
                    check(uri.scheme == ContentResolver.SCHEME_CONTENT && uri.authority != "com.voiceisolator.voice") {
                        "Choose a destination outside the app."
                    }
                    file.inputStream().use { src ->
                        checkNotNull(contentResolver.openOutputStream(uri)) { "Could not open destination." }.use {
                            src.copyTo(it)
                        }
                    }
                    "Saved · 48 kHz WAV"
                } catch (e: Exception) {
                    "Could not save WAV. ${e.message.orEmpty()}"
                }
                runOnUiThread { if (takeId == id) update(message) }
            }
        } else if (request == 1 && result == RESULT_OK) {
            val uri = data?.data ?: return
            whenIdle { loadPicked(uri) }
        }
    }

    private fun loadPicked(uri: Uri) {
        clearInput()
        openingSource = Bundle().apply { putParcelable("picked", uri) }
        work("Decoding recording…", opening = true) {
            val label = displayName(uri)
            showInput(AudioDecoder.decode(this,uri), label)
        }
    }

    private fun toggleRecord() {
        if (recording) { recording = false; scene.availability(false); return }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO),3)
            return
        }
        clearInput()
        recording = true
        work("Recording · 48 kHz mono") {
            try {
                val format = AudioFormat.ENCODING_PCM_FLOAT
                val min = AudioRecord.getMinBufferSize(Host.rate, AudioFormat.CHANNEL_IN_MONO, format)
                check(min > 0)
                val mic = AudioRecord(MediaRecorder.AudioSource.MIC,Host.rate,AudioFormat.CHANNEL_IN_MONO,format,maxOf(min,16384))
                val chunks = mutableListOf<FloatArray>()
                try {
                    mic.startRecording()
                    val limit = Audio.maxSeconds * Host.rate
                    var frames = 0
                    val chunk = FloatArray(4096)
                    while (recording && frames < limit) {
                        val n = mic.read(chunk,0,chunk.size,AudioRecord.READ_BLOCKING)
                        check(n >= 0) { "Microphone read failed ($n)" }
                        val kept = minOf(n, limit - frames)
                        if (kept > 0) chunks.add(chunk.copyOf(kept))
                        frames += kept
                    }
                    mic.stop()
                } finally { mic.release() }
                recording = false
                runOnUiThread { refresh() }
                val x = FloatArray(chunks.sumOf { it.size })
                var offset = 0
                for (chunk in chunks) { chunk.copyInto(x,offset); offset += chunk.size }
                showInput(x,"Microphone")
            } finally { recording = false }
        }
    }
    override fun onRequestPermissionsResult(code: Int, names: Array<out String>, grants: IntArray) {
        super.onRequestPermissionsResult(code,names,grants)
        if (code == 3 && grants.firstOrNull() == PackageManager.PERMISSION_GRANTED) whenIdle { toggleRecord() }
    }
    override fun onStart() { super.onStart(); visible=true }
    override fun onStop() { visible=false; recording=false; playback.stop(); super.onStop() }
}

internal data class TakeMode(val autostart: Boolean, val silentPlay: Boolean) {
    val blocksPlayer get() = autostart || silentPlay
    companion object {
        fun from(intent: Intent) = TakeMode(intent.getBooleanExtra("autostart",false),
            intent.getBooleanExtra("silent_play",false))
    }
}
