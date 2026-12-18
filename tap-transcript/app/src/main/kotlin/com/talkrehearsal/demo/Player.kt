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

import android.graphics.Color
import android.media.MediaPlayer
import android.text.*
import android.text.method.LinkMovementMethod
import android.text.style.BackgroundColorSpan
import android.text.style.ClickableSpan
import android.text.style.ForegroundColorSpan
import android.view.View
import android.widget.Button
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.util.Locale
import kotlin.math.roundToLong

/** One player per take. Seek completion, position and highlighting use the same WAV timeline. */
internal class Player(
    private val transcript: TextView,
    private val scroll: ScrollView,
    private val toggle: Button,
    private val clock: TextView,
    private val failure: (String, Throwable?) -> Unit,
    private val reportTap: (JSONObject) -> Unit
) {
    private var player: MediaPlayer? = null
    private var take: Take? = null
    private var ready = false
    private var active = -1
    private val ranges = mutableListOf<IntRange>()
    private val bg = BackgroundColorSpan(0xffcbf18b.toInt())
    private val fg = ForegroundColorSpan(0xff101512.toInt())
    private var pending: Int? = null
    private var simulate = false
    private val ticker = object : Runnable {
        override fun run() {
            val p = player ?: return
            if (!ready) return
            display(p.currentPosition)
            if (p.isPlaying) transcript.postDelayed(this, 40)
        }
    }

    init {
        toggle.isEnabled = false
        toggle.setOnClickListener {
            val p = player ?: return@setOnClickListener
            if (p.isPlaying) pause() else play(p)
        }
        transcript.movementMethod = LinkMovementMethod.getInstance()
        transcript.highlightColor = Color.TRANSPARENT
    }

    fun prepare(result: Take, onReady: () -> Unit) {
        clear()
        take = result
        val p = MediaPlayer()
        player = p
        p.setOnErrorListener { _, _, _ ->
            clear()
            failure("Cannot play this recording.", null)
            true
        }
        p.setOnPreparedListener {
            if (p !== player) return@setOnPreparedListener
            ready = true
            toggle.isEnabled = true
            render(result.words)
            display(0)
            onReady()
        }
        p.setOnCompletionListener {
            toggle.text = "Replay"
            transcript.removeCallbacks(ticker)
            display(p.duration)
        }
        p.setOnSeekCompleteListener {
            val index = pending ?: return@setOnSeekCompleteListener
            pending = null
            val position = p.currentPosition
            display(position)
            // Debug builds report finger taps too, so a phone run can check that a tap lands on its word.
            reportTap(JSONObject().put("word", index).put("text", result.words[index].text)
                .put("source", if (simulate) "debug" else "finger").put("position_ms", position)
                .put("requested_ms", (result.words[index].start!! * 1000).roundToLong()))
            if (!simulate) play(p)
        }
        try {
            p.setDataSource(result.audio.absolutePath)
            p.prepareAsync()
        } catch (e: Exception) {
            clear()
            failure("Cannot open the playback WAV.", e)
        }
    }

    private fun render(words: List<Word>) {
        val text = SpannableStringBuilder()
        words.forEachIndexed { i, word ->
            if (i > 0) text.append(' ')
            val start = text.length
            text.append(word.text)
            ranges += start until text.length
            val span = if (word.start == null) ForegroundColorSpan(0xff92a69a.toInt())
            else object : ClickableSpan() {
                override fun onClick(widget: View) = seek(i, false)
                override fun updateDrawState(ds: TextPaint) { ds.isUnderlineText = false }
            }
            text.setSpan(span, start, text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        transcript.setText(text, TextView.BufferType.SPANNABLE)
        scroll.scrollTo(0, 0)
    }

    fun seek(index: Int, debug: Boolean) {
        val p = player
        val start = take?.words?.getOrNull(index)?.start
        if (p == null || !ready || start == null) {
            failure("Choose a timed word in the current transcript.", null)
            return
        }
        pause()
        pending = index
        simulate = debug
        p.seekTo((start * 1000).roundToLong(), MediaPlayer.SEEK_CLOSEST)
    }

    private fun play(p: MediaPlayer) {
        p.start()
        toggle.text = "Pause"
        transcript.removeCallbacks(ticker)
        transcript.post(ticker)
    }

    fun pause() {
        pending = null
        if (ready && player?.isPlaying == true) player?.pause()
        transcript.removeCallbacks(ticker)
        toggle.text = "Play"
    }

    private fun display(ms: Int) {
        fun time(value: Int) = String.format(Locale.US, "%d:%02d", value/60000, value/1000%60)
        clock.text = time(ms) + "  /  " + time(player!!.duration)
        val pos = ms / 1000.0
        val index = take!!.words.indexOfFirst { it.start != null && it.start <= pos && pos < it.end!! }
        if (active == index) return
        active = index
        val text = transcript.text as Spannable
        text.removeSpan(bg)
        text.removeSpan(fg)
        if (index < 0) return
        val r = ranges[index]
        for (span in listOf(bg, fg)) text.setSpan(span, r.first, r.last+1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        val layout = transcript.layout ?: return
        val line = layout.getLineForOffset(r.first)
        val top = layout.getLineTop(line)
        if (top < scroll.scrollY || layout.getLineBottom(line) > scroll.scrollY + scroll.height)
            scroll.smoothScrollTo(0, maxOf(0, top - scroll.height/3))
    }

    fun clear() {
        transcript.removeCallbacks(ticker)
        pending = null
        ready = false
        player?.release()
        player = null
        take?.audio?.delete()
        take = null
        active = -1
        ranges.clear()
        toggle.text = "Play"
        toggle.isEnabled = false
        clock.text = "0:00  /  0:00"
        transcript.text = ""
    }
}
