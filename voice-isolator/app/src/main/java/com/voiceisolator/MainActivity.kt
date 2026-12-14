package com.voiceisolator

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentResolver
import android.content.Intent
import android.content.pm.PackageManager
import android.media.*
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.OpenableColumns
import android.util.Log
import android.view.WindowInsets
import android.view.WindowInsetsController
import androidx.core.content.IntentCompat
import androidx.core.content.FileProvider
import com.voiceisolator.host.Audio
import com.voiceisolator.host.Host
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class MainActivity : Activity() {
    private lateinit var scene: StudioScreen
    private var take = TakeMode(false, false)
    private var visible = false
    private var graph: Engine.Graph? = null
    private var original = FloatArray(0)
    private var sourceName = ""
    private var inputPath = ""
    private var voice: File? = null
    private var busy = false
    private var pending: Pair<Intent, Boolean>? = null
    @Volatile private var recording = false
    private lateinit var playback: Playback
    private var originalFile: File? = null
    private val tag = "VoiceIsolator"
    private val clips = listOf("street-voice-note", "street-reminder", "wind-thanks")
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
        scene.hideTiming = hideTimingFor(intent)
        playback = Playback(scene,scene.picture::playhead,::update)
        scene.setOnApplyWindowInsetsListener { view, insets ->
            val bars=insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            view.setPadding(bars.left,bars.top,bars.right,bars.bottom)
            insets
        }
        scene.onMenu = ::showOptions
        scene.onAction = {
            when {
                recording -> toggleRecord()
                busy -> Unit
                graph == null || original.isEmpty() -> loadIntent(intent)
                voice != null -> sendVoice()
                else -> startIsolation()
            }
        }
        scene.onListen = { after ->
            if (!busy) {
                scene.select(after)
                val file = if (after) voice else originalFile
                if (file != null) playback.toggle(take,file,original.size.toDouble()/Host.rate)
            }
        }
        setContentView(scene)
        loadIntent(intent)
    }

    private fun showOptions() {
        val actions = linkedMapOf<String, () -> Unit>()
        if (!busy) {
            actions["Pick recording"] = {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).setType("audio/*")
                    .addCategory(Intent.CATEGORY_OPENABLE),1)
            }
            actions["Examples"] = {
                AlertDialog.Builder(this).setTitle("Pick an example").setItems(clips.toTypedArray()) { _,i ->
                    loadExample(clips[i])
                }.show()
            }
            actions["Record"] = { toggleRecord() }
            if (voice != null) {
                actions["Save WAV"] = {
                    startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).setType("audio/wav")
                        .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE,voice?.name),2)
                }
                actions["Isolate again"] = { startIsolation() }
            }
        }
        actions["About"] = {
            AlertDialog.Builder(this).setTitle("About Voice Isolator")
                .setMessage(assets.open("credits.txt").bufferedReader().use { it.readText() })
                .setPositiveButton("Close",null).show()
        }
        AlertDialog.Builder(this).setTitle("Recording options").setItems(actions.keys.toTypedArray()) { _,i ->
            actions.values.elementAt(i).invoke()
        }.show()
    }

    private fun sendVoice() {
        val file = voice ?: return
        val uri = FileProvider.getUriForFile(this,"com.voiceisolator.voice",file)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("audio/wav")
            .putExtra(Intent.EXTRA_STREAM,uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION),"Send voice"))
    }
    private fun refresh() {
        scene.availability(recording || !busy)
        if (recording) scene.utilityAction("Stop recording")
        else if (!busy && (graph == null || original.isEmpty())) scene.utilityAction("Retry setup")
    }
    private fun update(message: String) = runOnUiThread { if (!isDestroyed) scene.message(message) }
    private fun work(message: String, job: () -> Unit) {
        playback.stop()
        busy = true
        scene.message(message)
        refresh()
        Engine.worker.execute {
            try { job() } catch (e: Exception) {
                Log.e(tag,"Failed",e)
                runOnUiThread { busy = false; voice = null; scene.idle(); scene.message(e.message ?: "Failed"); refresh(); nextTake() }
            }
        }
    }
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val hideTiming = hideTimingFor(intent)
        val requested = intent.isAudioShare() || intent.hasExtra("label") || intent.hasExtra("input") || intent.hasExtra("autostart") || intent.hasExtra("silent_play")
        if (busy) {
            pending = intent to hideTiming
        } else if (requested) {
            scene.hideTiming = hideTiming
            loadIntent(intent)
        } else {
            scene.hideTiming = hideTiming
            playback.stop()
            scene.sampleLabel(null)
            take = TakeMode(false,false)
        }
    }
    private fun nextTake(): Boolean {
        val next = pending ?: return false
        pending = null
        scene.hideTiming = next.second
        loadIntent(next.first)
        return true
    }
    private fun Intent.isAudioShare() = action == Intent.ACTION_SEND || action == Intent.ACTION_VIEW

    private fun clearInput() {
        original = FloatArray(0)
        originalFile = null
        sourceName = ""
        inputPath = ""
        voice = null
        scene.clearSource()
    }

    private fun loadIntent(intent: Intent) {
        val shared = intent.isAudioShare()
        val path = intent.getStringExtra("input")
        take = if (shared) TakeMode(false, false) else TakeMode.from(intent)
        val auto = take.autostart
        val name = path?.let { File(it).nameWithoutExtension } ?: clips.first()
        clearInput()
        scene.sampleLabel(intent.getStringExtra("label"))
        work("Opening recording…") {
            if (take.blocksPlayer) {
                val audio = requireNotNull(getSystemService(AudioManager::class.java))
                require(audio.getStreamVolume(AudioManager.STREAM_MUSIC) == 0) { "Set media volume to zero for autostart or silent_play" }
            }
            if (shared) {
                val uri = if (intent.action == Intent.ACTION_VIEW) intent.data else
                    IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                        ?: intent.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.uri
                require(uri?.scheme == ContentResolver.SCHEME_CONTENT) { "Share an audio file from its provider." }
                openShared(requireNotNull(uri))
            } else {
                val file = path?.let { File(it).canonicalFile }
                if (file != null) require(file.parentFile == filesDir.canonicalFile) { "The input file must be in the app's files folder" }
                val x = if (file == null) exampleTrack(name).mono else loadTake(file)
                showInput(x,name,path ?: "$name.wav")
            }
            val prepared = Engine.prepare(applicationContext,::update)
            runOnUiThread {
                if (!isDestroyed) {
                    graph = prepared
                    ready()
                    if (auto && !busy) startIsolation()
                }
            }
        }
    }
    private fun displayName(uri: Uri): String {
        val providerName = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0) else null
        }
        return File(providerName ?: uri.lastPathSegment ?: "Recording").name.ifBlank { "Recording" }
    }

    private fun openShared(uri: Uri) {
        val label = displayName(uri)
        val dir = File(filesDir, "imports").apply { mkdirs() }
        val staging = File.createTempFile("audio-", ".part", dir)
        try {
            requireNotNull(contentResolver.openInputStream(uri)) { "Could not open shared audio." }.use { input ->
                staging.outputStream().use { output -> input.copyTo(output) }
            }
            val x = loadTake(staging)
            val copy = File(dir, "shared-audio")
            check(staging.renameTo(copy)) { "Could not store shared audio." }
            showInput(x, File(label).nameWithoutExtension, copy.path, label)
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
            val track = try { Audio.read(file.readBytes()) } catch (_: IllegalArgumentException) { null }
            if (track != null) return Audio.resample(track.mono, track.rate)
        }
        return AudioDecoder.decode(this,Uri.fromFile(file))
    }
    private fun exampleTrack(name: String) = assets.open("$name.wav").use { Audio.read(it.readBytes()) }
    private fun loadExample(name: String) = work("Opening example…") {
        showInput(exampleTrack(name).mono,name,"$name.wav")
        runOnUiThread { ready() }
    }
    private fun ready() {
        if (nextTake()) return
        busy = false
        scene.idle()
        scene.message(when (graph?.backend) {
            "GPU" -> "Ready · GPU"
            "CPU" -> "GPU unavailable · CPU (8 threads)"
            else -> "Model setup incomplete"
        })
        refresh()
    }
    private fun showInput(x: FloatArray, name: String, path: String, display: String = File(path).name) {
        require(x.isNotEmpty())
        val preview = Spectrogram.render(x)
        val wav = File(cacheDir,"original.wav")
        Audio.write(wav,x)
        runOnUiThread {
            original = x
            originalFile = wav
            sourceName = name
            inputPath = path
            voice = null
            scene.showSource(display,preview,x.size.toDouble()/Host.rate)
        }
    }
    private fun startIsolation() {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val engine = graph ?: return
        val x = original
        val name = sourceName.replace(Regex("[^a-zA-Z0-9._-]"),"_").take(100)
        val path = inputPath
        val device = if (engine.backend == "GPU") "On-device GPU" else "GPU unavailable · CPU"
        scene.working(t0,device)
        voice = null
        work(device) {
            val times = JSONArray()
            var total = 0.0
            var column = 0
            val y = Host.enhance(x, { inputs ->
                val begin = SystemClock.elapsedRealtimeNanos()
                engine.run(inputs).also { times.put((SystemClock.elapsedRealtimeNanos()-begin)/1e6) }
            }) { partial, n ->
                if (n == x.size) total = (SystemClock.elapsedRealtimeNanos()-t0)/1e6
                val end = (n.toLong()*Spectrogram.columns/x.size).toInt()
                if (end > column) {
                    val start = column
                    val image = Spectrogram.render(partial,start,end)
                    runOnUiThread {
                        scene.picture.replace(start,image)
                        if (n == x.size) scene.finishTimer(total)
                    }
                    column = end
                }
            }
            val dir = File(filesDir,"renders").apply { mkdirs() }
            val wav = File(dir,"${name}_voice.wav")
            val tmp = File(dir,"voice.partial")
            Audio.write(tmp,y)
            check(tmp.renameTo(wav))
            val seconds = x.size.toDouble()/Host.rate
            val json = JSONObject().put("input_file",path).put("audio_seconds",seconds)
                .put("windows",times.length()).put("graph_ms",times).put("total_ms",total)
                .put("backend",engine.backend).put("voice_file",wav.absolutePath)
                .put("silent_play",take.silentPlay)
            val result = File(dir,"$name.json")
            val staging = File(dir,"record.partial")
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                val delay = (scene.picture.revealEnd - SystemClock.uptimeMillis()).coerceAtLeast(0)
                scene.postDelayed({
                    if (!isDestroyed) {
                        voice = wav
                        busy = false
                        scene.result(total,device)
                        if (take.silentPlay && visible) json.put("play_start_epoch_ms",playback.silent(wav,seconds))
                        val line = json.toString()
                        try {
                            staging.writeText(line+"\n")
                            check(staging.renameTo(result))
                            Log.i(tag,line)
                        } catch (e: Exception) {
                            Log.e(tag,"Take record",e)
                            scene.message("Could not save the run record")
                        }
                        refresh()
                        nextTake()
                    }
                },delay)
            }
        }
    }
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        super.onActivityResult(request,result,data)
        val uri = data?.data ?: return
        if (result != RESULT_OK) return
        if (request == 1) {
            clearInput()
            work("Decoding recording…") {
                val label = displayName(uri)
                showInput(AudioDecoder.decode(this,uri),File(label).nameWithoutExtension,label)
                runOnUiThread { ready() }
            }
        } else if (request == 2) {
            val file = voice ?: return
            work("Saving voice…") {
                file.inputStream().use { src -> requireNotNull(contentResolver.openOutputStream(uri)).use { src.copyTo(it) } }
                runOnUiThread { busy = false; scene.message("Saved · 48 kHz WAV"); refresh(); nextTake() }
            }
        }
    }
    private fun toggleRecord() {
        if (recording) { recording = false; scene.availability(false); return }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO),3)
            return
        }
        recording = true
        scene.idle()
        work("Recording · 48 kHz mono") {
            try {
                val format = AudioFormat.ENCODING_PCM_FLOAT
                val min = AudioRecord.getMinBufferSize(Host.rate, AudioFormat.CHANNEL_IN_MONO, format)
                check(min > 0)
                val mic = AudioRecord(MediaRecorder.AudioSource.MIC,Host.rate,AudioFormat.CHANNEL_IN_MONO,format,maxOf(min,16384))
                val chunks = mutableListOf<FloatArray>()
                try {
                    mic.startRecording()
                    val chunk = FloatArray(4096)
                    while (recording) {
                        val n = mic.read(chunk,0,chunk.size,AudioRecord.READ_BLOCKING)
                        check(n >= 0) { "Microphone read failed ($n)" }
                        if (n > 0) chunks.add(chunk.copyOf(n))
                    }
                } finally { mic.release() }
                val x = FloatArray(chunks.sumOf { it.size })
                var offset = 0
                for (chunk in chunks) { chunk.copyInto(x,offset); offset += chunk.size }
                showInput(x,"Microphone","Microphone")
                runOnUiThread { ready() }
            } finally { recording = false; runOnUiThread { refresh() } }
        }
    }
    override fun onRequestPermissionsResult(code: Int, names: Array<out String>, grants: IntArray) {
        super.onRequestPermissionsResult(code,names,grants)
        if (code == 3 && grants.firstOrNull() == PackageManager.PERMISSION_GRANTED) toggleRecord()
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
