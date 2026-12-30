package com.pockettts

import android.app.Activity
import android.os.Bundle
import android.view.WindowManager
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class CheckActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val label = TextView(this)
        setContentView(label)
        if (state != null) return

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        label.text = "Checking speech…"

        val dir = requireNotNull(getExternalFilesDir(null))
        val models = File(dir, Models.FOLDER)
        val rounds = intent.getIntExtra("rounds", 3)
        val warm = intent.getIntExtra("warm", 1)
        val parallel = intent.getBooleanExtra("overlap", false)
        val threads = intent.getIntExtra("threads", 4)

        worker.execute {
            val runs = JSONArray()
            val report = JSONObject()
                .put("runs", runs)
                .put("overlap", parallel)
                .put("threadsPerGraph", if (parallel) minOf(threads, 2) else threads)

            val target = File(dir, "result.json")
            target.delete()

            try {
                require(rounds > 0 && warm >= 0 && threads in 1..8)
                check(Models.ready(models)) { "Model files missing or incomplete." }

                val raw = File(dir, "cases.json").readText().trim()
                val cases = if (raw.startsWith("[")) JSONArray(raw)
                    else JSONArray().put(JSONObject(raw))
                require(cases.length() > 0)

                val ids = HashSet<String>()
                val start = System.nanoTime()

                PocketTts(models, threads, cacheDir, parallel).use { engine ->
                    report.put("openMs", (System.nanoTime() - start) / 1e6)

                    for (i in 0 until cases.length()) {
                        val item = cases.getJSONObject(i)
                        val id = item.getString("id")
                        require(id.matches(Regex("[a-zA-Z0-9_-]+")) && ids.add(id))

                        val text = item.getString("text")
                        val voice = item.optString("voice", "alba")
                        val seed = item.optLong("seed", 0).also {
                            require(it in 0..4294967295L)
                        }.toInt()

                        val skip = !item.optBoolean("keepSilence")

                        repeat(warm) {
                            engine.speak(text, voice, seed, skip) { true }
                        }

                        for (r in 1..rounds) {
                            val pcm = ArrayList<FloatArray>()
                            var last = 0L
                            var gap = 0L

                            val result = engine.speak(text, voice, seed, skip) {
                                val now = System.nanoTime()
                                if (last != 0L) gap = maxOf(gap, now - last)
                                last = now
                                pcm.add(it)
                                true
                            }

                            val times = JSONObject()
                            for ((key, t) in result.graphs) {
                                times.put(key, JSONObject().put("ms", t.ms).put("calls", t.calls))
                            }

                            val peak = File("/proc/self/status").useLines { lines ->
                                lines.first { it.startsWith("VmHWM:") }
                                    .filter { it.isDigit() }
                                    .toLong()
                            }

                            runs.put(JSONObject()
                                .put("id", id)
                                .put("round", r)
                                .put("firstMs", result.firstMs ?: JSONObject.NULL)
                                .put("totalMs", result.totalMs)
                                .put("speechS", result.seconds)
                                .put("graphs", times)
                                .put("maxGapMs", gap / 1e6)
                                .put("peakVmHWMKiB", peak)
                                .put("tokens", JSONArray(result.tokens)))

                            if (r == rounds) {
                                Wav(File(dir, "out_$id.wav")).use { wav ->
                                    pcm.forEach(wav::append)
                                }
                            }
                        }
                    }
                }
            } catch (e: Throwable) {
                report.put("error", e.toString())
            }

            val message = try {
                val temp = File(dir, "result.tmp")
                temp.writeText(report.toString(2))
                check(temp.renameTo(target))
                if (report.has("error")) "Check failed. See result.json."
                else "Saved result.json."
            } catch (e: Exception) {
                "Could not save result.json."
            }

            runOnUiThread {
                label.text = message
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                finish()
            }
        }
    }
}
