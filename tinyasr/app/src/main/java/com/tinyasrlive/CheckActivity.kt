package com.tinyasrlive

import android.app.Activity
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs clips through the app's own code, for scripts. cases.json: {"pack": "ja", "clips": [{"id", "file", "language"}]};
 * a file is a recording or a video, or 16 kHz mono 16-bit sound without a header when its name ends in .s16.
 * The pack is a folder beside cases.json; a published pack that is not there is downloaded. Results: result.json.
 */
class CheckActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val label = TextView(this)
        setContentView(label)
        if (state != null) return
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        label.text = "Checking…"

        val dir = Models.root(this)
        val gpu = intent.getBooleanExtra("gpu", true)
        val live = intent.getBooleanExtra("live", false)
        val rounds = intent.getIntExtra("rounds", 1)
        val threads = intent.getIntExtra("threads", 4)
        val beam = intent.getIntExtra("beam", TinyAsr.BEAM)
        worker.execute {
            val runs = JSONArray()
            val report = JSONObject().put("gpu", gpu).put("live", live).put("threads", threads).put("beam", beam).put("runs", runs)
            try {
                val cases = JSONObject(File(dir, "cases.json").readText())
                val clips = cases.getJSONArray("clips")
                val folder = File(dir, cases.getString("pack"))
                val pack = Models.languages(this).map { it.pack }.firstOrNull { it.name == folder.name }
                if (pack != null && !File(folder, "tokens.json").exists()) { // downloads it, like the app's button
                    val begin = System.nanoTime()
                    Models.download(dir, pack, gpu, { false }) {}
                    report.put("downloadMs", (System.nanoTime() - begin) / 1e6)
                }
                val start = System.nanoTime()
                TinyAsr(folder, gpu, cacheDir.resolve("gpu"), threads).use { asr ->
                    report.put("openMs", (System.nanoTime() - start) / 1e6)
                    for (round in 1..rounds) for (i in 0 until clips.length()) {
                        val clip = clips.getJSONObject(i)
                        val file = File(dir, clip.getString("file"))
                        val language = asr.languages.indexOf(clip.getString("language"))
                        val run = JSONObject().put("id", clip.getString("id")).put("round", round)
                        (if (file.extension == "s16") Samples(raw(file)) else SoundFile(this, Uri.fromFile(file))).use { sound ->
                            if (live) listen(asr, language, sound.part(0, Int.MAX_VALUE), beam, run) else whole(asr, language, sound, beam, run)
                            runs.put(run.put("seconds", sound.samples / Mel.RATE.toDouble()))
                        }
                    }
                }
                val memory = File("/proc/self/status").readLines().first { it.startsWith("VmHWM:") }
                report.put("peakKiB", memory.filter { it.isDigit() }.toLong())
            } catch (e: Throwable) {
                report.put("error", e.stackTraceToString())
            }
            val part = File(dir, "result.tmp")
            part.writeText(report.toString(1))
            part.renameTo(File(dir, "result.json"))
            runOnUiThread { finish() }
        }
    }

    private fun raw(file: File): FloatArray {
        val samples = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(samples.capacity()) { samples[it] / 32768f }
    }

    private fun whole(asr: TinyAsr, language: Int, sound: Sound, beam: Int, run: JSONObject): JSONObject {
        val clip = sound.part(0, 20 * Mel.RATE)
        val start = System.nanoTime()
        if (asr.frames(clip.size) > asr.longest) { // a long recording, in parts
            val text = StringBuilder()
            Recording.transcribe(asr, language, sound, { false }) { part, _ -> part.forEach { text.append(it.text) } }
            return run.put("ms", (System.nanoTime() - start) / 1e6).put("text", text.toString().trim())
        }
        val tokens = asr.recognize(clip, language, beam)
        return run.put("ms", (System.nanoTime() - start) / 1e6)
            .put("encoderMs", asr.times.encoder).put("searchMs", asr.times.search)
            .put("window", asr.times.window).put("tokens", tokens.size).put("text", asr.text(tokens))
    }

    /** The sound comes in steps of 0.32 s, as from the microphone, but without the waiting. */
    private fun listen(asr: TinyAsr, language: Int, sound: FloatArray, beam: Int, run: JSONObject): JSONObject {
        val live = Live(asr, language, beam)
        val times = JSONArray()
        var first = -1.0
        for (at in sound.indices step Live.STEP) {
            live.add(sound.copyOfRange(at, minOf(at + Live.STEP, sound.size)))
            val start = System.nanoTime()
            live.hear()
            times.put((System.nanoTime() - start) / 1e6)
            if (first < 0 && (live.done + live.draft).isNotBlank()) first = live.now
        }
        live.finish()
        return run.put("ms", times).put("firstTextAt", first).put("text", live.done)
    }
}
