/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.talkrehearsal.demo

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.SystemClock.elapsedRealtime
import android.util.AtomicFile
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.*
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private companion object {
        val worker = Executors.newSingleThreadExecutor()
        const val TAG = "TapTranscript"
        const val MIC = 1
        const val PICK = 2
        val paper = 0xfff3f6ed.toInt()
        val mint = 0xffcbf18b.toInt()
        val muted = 0xffb4c5ba.toInt()
        val ink = 0xff101512.toInt()
    }

    private lateinit var record: Button
    private lateinit var pick: Button
    private lateinit var status: TextView
    private lateinit var player: Player
    private lateinit var transcript: TextView
    private var model: Models? = null
    private var modelMs = 0L
    private var busy = false
    private var capture: Capture? = null
    @Volatile private var closed = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        screen()
        prepare(if (savedInstanceState == null) intent else null)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (!BuildConfig.DEBUG || busy) return
        if (model == null) prepare(intent) else handleDebug(intent)
    }

    private fun ui(action: () -> Unit) = runOnUiThread { if (!closed) action() }
    private fun progress(line: String) = ui { status.text = line }
    private fun dp(n: Int) = (n * resources.displayMetrics.density).roundToInt()

    private fun label(title: String, size: Float, color: Int = paper) = TextView(this).apply {
        text = title
        textSize = size
        setTextColor(color)
        isSoundEffectsEnabled = false
    }

    private fun button(title: String, primary: Boolean = false) = Button(this).apply {
        text = title
        isAllCaps = false
        isSoundEffectsEnabled = false
        textSize = 16f
        setTextColor(if (primary) ink else paper)
        background = GradientDrawable().apply {
            cornerRadius = dp(14).toFloat()
            setColor(if (primary) mint else 0xff26362e.toInt())
        }
    }

    private fun screen() {
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ink)
            setOnApplyWindowInsetsListener { v, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(bars.left+dp(20), bars.top+dp(12), bars.right+dp(20), bars.bottom+dp(12))
                insets
            }
        }
        fun row(view: View, margin: Int = 0, weight: Float = 0f) {
            page.addView(view, LinearLayout.LayoutParams(-1, if (weight > 0) 0 else -2, weight).apply {
                topMargin = dp(margin)
            })
        }
        row(label("Tap Transcript", 30f).apply { setTypeface(typeface, Typeface.BOLD) })
        row(label("ENGLISH    /    ON DEVICE    /    5 MIN MAX", 12f, mint).apply { letterSpacing = .08f }, 3)
        record = button("Record", true).apply {
            setOnClickListener {
                when {
                    capture != null -> capture?.stopping = true
                    model == null -> prepare(null)
                    checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED -> take()
                    else -> requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC)
                }
            }
        }
        pick = button("Choose WAV").apply {
            setOnClickListener {
                player.pause()
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    type = "audio/*"
                    addCategory(Intent.CATEGORY_OPENABLE)
                }, PICK)
            }
        }
        row(LinearLayout(this).apply {
            addView(record, LinearLayout.LayoutParams(0, dp(50), 1f))
            addView(pick, LinearLayout.LayoutParams(0, dp(50), 1f).apply { leftMargin = dp(10) })
        }, 18)
        status = label("Preparing model…", 15f, muted)
        row(status, 12)
        // A plain View with wrap_content height fills all the space left, so the divider gets a fixed height.
        page.addView(View(this).apply { setBackgroundColor(0xff36463d.toInt()) },
            LinearLayout.LayoutParams(-1, dp(1)).apply { topMargin = dp(14) })
        transcript = label("", 23f).apply { setLineSpacing(dp(7).toFloat(), 1f) }
        val scroll = ScrollView(this).apply { addView(transcript) }
        row(scroll, 12, 1f)
        val toggle = button("Play")
        val clock = label("0:00  /  0:00", 16f, muted).apply { typeface = Typeface.MONOSPACE }
        row(LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(clock, LinearLayout.LayoutParams(0, -2, 1f))
            addView(toggle, LinearLayout.LayoutParams(dp(112), dp(48)))
        }, 10)
        setContentView(page)
        player = Player(transcript, scroll, toggle, clock, ::failure) { json -> save("last_tap.json", json) }
    }

    private fun controls(working: Boolean) {
        busy = working
        record.isEnabled = !working || capture != null
        pick.isEnabled = !working && model != null
        record.alpha = if (record.isEnabled) 1f else .45f
        pick.alpha = if (pick.isEnabled) 1f else .45f
        record.text = when {
            capture != null -> "Stop"
            !working && model == null -> "Retry"
            else -> "Record"
        }
        status.keepScreenOn = working
    }

    private fun failure(line: String, cause: Throwable?) {
        capture = null
        controls(false)
        status.setTextColor(0xffffbb9d.toInt())
        status.text = line
        Log.e(TAG, line, cause)
    }

    private fun prepare(request: Intent?) {
        controls(true)
        status.setTextColor(muted)
        worker.execute {
            val start = elapsedRealtime()
            try {
                val file = Models.obtain(filesDir, ::progress)
                val elapsed = elapsedRealtime() - start
                ui {
                    model = file
                    modelMs = elapsed
                    status.text = "Ready · 16 kHz mono, 16-bit PCM WAV"
                    transcript.text = "Record or choose a WAV, then tap any timed word to listen from there."
                    controls(false)
                    if (request != null) handleDebug(request)
                }
            } catch (e: Exception) {
                val line = (e as? ModelProblem)?.line ?: "Cannot prepare models. Check storage and retry."
                ui { failure(line, e) }
            }
        }
    }

    private fun handleDebug(request: Intent) {
        if (!BuildConfig.DEBUG) return
        val path = request.getStringExtra("input")
        if (path != null) {
            take {
                val file = File(path).let { if (it.isAbsolute) it else File(filesDir, path) }.canonicalFile
                require(file.toPath().startsWith(filesDir.canonicalFile.toPath()) && file.extension.equals("wav", true))
                Pcm.decode(file.inputStream())
            }
        } else if (request.hasExtra("word")) {
            File(filesDir, "last_tap.json").delete()
            player.seek(request.getIntExtra("word", -1), true)
        }
    }

    private fun save(name: String, json: JSONObject) {
        if (!BuildConfig.DEBUG) return
        val file = AtomicFile(File(filesDir, name))
        try {
            val out = file.startWrite()
            try {
                out.write(json.toString().toByteArray())
                file.finishWrite(out)
            } catch (e: Exception) {
                file.failWrite(out)
                throw e
            }
            Log.i(TAG, "Wrote $name")
        } catch (e: Exception) {
            failure("Cannot save the debug report.", e)
        }
    }

    private fun take(source: (() -> FloatArray)? = null) {
        val file = model ?: return
        if (busy) return
        player.clear()
        val recorder = if (source == null) Capture() else null
        capture = recorder
        controls(true)
        status.setTextColor(muted)
        status.text = if (source == null) "Recording…" else "Reading WAV…"
        if (BuildConfig.DEBUG) {
            File(filesDir, "last_run.json").delete()
            File(filesDir, "last_tap.json").delete()
        }
        worker.execute {
            try {
                val at = elapsedRealtime()
                val pcm = try {
                    source?.invoke() ?: recorder!!.run { n, _ -> progress("Recording · ${n / RATE} s") }
                } catch (e: Exception) {
                    throw Problem(if (source == null) "Microphone unavailable. Check permission and retry."
                        else "Cannot decode this file. Choose a 16 kHz mono 16-bit PCM WAV up to 5 minutes.", e)
                }
                if (closed) return@execute
                ui { capture = null; controls(true) }
                Transcription.checkAudio(pcm)
                val result = Transcription.run(applicationContext, file, pcm, elapsedRealtime()-at, modelMs, ::progress)
                runOnUiThread {
                    if (closed) result.audio.delete()
                    else player.prepare(result) {
                        controls(false)
                        status.text = if (result.words.any { it.start == null }) "Gray words could not be timed."
                            else "Tap a word to play from there."
                        save("last_run.json", result.report)
                    }
                }
            } catch (e: Problem) {
                ui { failure(e.message!!, e) }
            } catch (e: Exception) {
                ui { failure("Could not transcribe this audio. Try a shorter recording.", e) }
            } catch (e: LinkageError) {
                ui { failure("Speech runtime unavailable. Reinstall the app.", e) }
            }
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == MIC && !busy) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) take()
            else failure("Microphone permission denied. Allow recording or choose a WAV.", null)
        }
    }

    @Deprecated("Platform document picker callback")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data ?: return
        if (requestCode == PICK && resultCode == RESULT_OK) {
            take { Pcm.decode(requireNotNull(contentResolver.openInputStream(uri))) }
        }
    }

    override fun onStop() {
        capture?.stopping = true
        player.pause()
        super.onStop()
    }

    override fun onDestroy() {
        closed = true
        capture?.stopping = true
        player.clear()
        super.onDestroy()
    }
}
