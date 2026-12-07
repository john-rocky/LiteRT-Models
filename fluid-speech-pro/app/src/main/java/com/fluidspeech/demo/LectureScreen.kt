package com.fluidspeech.demo

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Typeface
import android.os.SystemClock
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.*
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import java.util.Locale

internal class LectureScreen(
    context: Context,
    pick: () -> Unit,
    settings: () -> Unit,
    private val onSeek: (Word) -> Unit,
) : LinearLayout(context) {
    private val display = context.resources.getFont(R.font.barlow_condensed_semibold)
    private val mono = Typeface.MONOSPACE
    private val normal = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    private fun d(n: Int) = context.dp(n)

    private fun box(horizontal: Boolean = false) =
        LinearLayout(context).apply {
            orientation = if (horizontal) HORIZONTAL else VERTICAL
            if (horizontal) gravity = Gravity.CENTER_VERTICAL
        }

    private fun label(size: Float, color: Int = Ink.paper, face: Typeface = normal) =
        TextView(context).apply {
            textSize = size
            setTextColor(color)
            typeface = face
            includeFontPadding = false
        }

    private fun caption(value: String) =
        label(10f, Ink.dim, mono).apply {
            text = value
            letterSpacing = .13f
        }

    private fun lp(w: Int, h: Int, weight: Float = 0f) =
        LayoutParams(if (w < 0) w else d(w), if (h < 0) h else d(h), weight)

    private fun LinearLayout.gap(h: Int) = addView(Space(context), lp(1, h))

    private fun LinearLayout.pad(h: Int, v: Int) = setPadding(d(h), d(v), d(h), d(v))

    private fun line() = View(context).apply { setBackgroundColor(Ink.border) }

    private val idle = box()
    private val readyPage = ScrollView(context).apply { isFillViewport = true }
    private val recording = label(42f, Ink.paper, display)
    private val recordingLength = label(25f, Ink.lime, mono)
    private val transcribe = Button(context)
    private val active = box()
    private val message = label(13f, Ink.dim)
    private val notice = label(13f, Ink.amber)
    private val counter = label(59f, Ink.paper, display)
    private val elapsed = label(59f, Ink.lime, display)
    private val total = label(16f, Ink.dim, mono)
    private val timeline = WordTimeline(context)
    private val source = label(13f, Ink.dim)
    private val stageTop = caption("TRANSCRIBED")
    private val chip = box(true)
    private val ratio = label(47f, Ink.ground, display)
    private val chipCaption = label(14f, Ink.ground)
    private val reader = TranscriptReader(context, ::seek)
    private val panel = box()
    val search = EditText(context)
    private val matchCount = label(12f, Ink.dim, mono)
    private val hitsRow = RecyclerView(context)
    private val chips = HitChips()
    private val tokenTime = label(12f, Ink.amber, mono)
    private var body = ""
    private var words = emptyList<Word>()
    var hits = emptyList<Word>()
        private set

    private var totalSeconds: Double? = null
    private var displayed = 0.0
    private var rolling: ValueAnimator? = null
    private var tickStart = 0L
    private var queryTask: Runnable? = null
    private var automatic = false
    private var keyboardVisible = false
    private var working = false
    var complete = false
        private set

    private val ticker =
        object : Runnable {
            override fun run() {
                if (working && tickStart != 0L) {
                    elapsed.text = seconds((SystemClock.elapsedRealtime() - tickStart).toDouble())
                    postDelayed(this, 100)
                }
            }
        }

    init {
        orientation = VERTICAL
        isFocusableInTouchMode = true
        setBackgroundColor(Ink.ground)
        setPadding(d(22), 0, d(22), d(12))
        val header = box(true)
        val brand =
            Glyph(context, Symbol.Brand, Ink.ground).apply {
                background = context.surface(Ink.lime, 9)
            }
        header.addView(brand, lp(32, 32))
        header.addView(
            label(19f).apply {
                text = "Fluid Speech"
                setPadding(d(9), 0, 0, 0)
            },
            lp(0, -2, 1f),
        )
        header.addView(
            Glyph(context, Symbol.Settings, Ink.dim).apply {
                background = context.surface(Ink.panel, 24, Ink.border)
                contentDescription = "Recording and backend settings"
                setOnClickListener { settings() }
            },
            lp(44, 44),
        )
        addView(header, lp(-1, 60))
        addView(line(), lp(-1, 1))
        addView(idle, lp(-1, 0, 1f))
        addView(readyPage, lp(-1, 0, 1f))
        readyPage.visibility = GONE
        val ready = box()
        readyPage.addView(ready)
        ready.gap(20)
        val card =
            box().apply {
                background = context.surface(Ink.panel, 20, Ink.border)
                pad(20, 18)
            }
        card.addView(caption("RECORDING"))
        card.addView(CoverArt(context), lp(-1, 116, 1f))
        card.gap(8)
        card.addView(recording)
        card.gap(7)
        card.addView(recordingLength)
        card.minimumHeight = d(204)
        ready.addView(card, lp(-1, -2, 1f))
        val actions =
            box().apply {
                gravity = Gravity.CENTER
                pad(0, 20)
            }
        transcribe.apply {
            setText(R.string.transcribe)
            isAllCaps = false
            typeface = this@LectureScreen.display
            textSize = 30f
            setTextColor(Ink.ground)
            backgroundTintList = null
            background =
                android.graphics.drawable.RippleDrawable(
                    android.content.res.ColorStateList.valueOf(0x33000000),
                    context.surface(Ink.lime, 88),
                    null,
                )
            stateListAnimator = null
            isSoundEffectsEnabled = false
        }
        actions.addView(transcribe, lp(176, 176))
        actions.gap(8)
        actions.addView(
            Button(context, null, android.R.attr.borderlessButtonStyle).apply {
                setText(R.string.open_recording)
                isAllCaps = false
                setTextColor(Ink.paper)
                setOnClickListener { pick() }
            },
            lp(-2, 48),
        )
        ready.addView(actions, lp(-1, -2))
        addView(active, lp(-1, 0, 1f))
        active.visibility = GONE
        idle.gap(22)
        idle.addView(caption("TRANSCRIPTION").apply { setTextColor(Ink.lime) })
        idle.gap(7)
        idle.addView(
            label(56f, Ink.paper, display).apply {
                text = "Audio into\nsearchable text."
                setLineSpacing(-d(5).toFloat(), 1f)
            }
        )
        idle.gap(10)
        idle.addView(
            label(16f, Ink.dim).apply {
                text = "Follow the transcript. Find a word to jump to its time."
            }
        )
        idle.addView(CoverArt(context), lp(-1, 0, 1f))
        idle.addView(
            message.apply {
                text = "On-device transcription"
                gravity = Gravity.CENTER
            },
            lp(-1, -2),
        )
        idle.gap(12)
        val button =
            box(true).apply {
                pad(17, 0)
                background = context.surface(Ink.lime, 16)
                isFocusable = true
                contentDescription = "Choose recording"
                setOnClickListener { pick() }
            }
        button.addView(Glyph(context, Symbol.File, Ink.ground), lp(25, 25))
        button.addView(
            label(18f, Ink.ground).apply {
                text = "Choose recording"
                setPadding(d(12), 0, 0, 0)
            },
            lp(0, -2, 1f),
        )
        button.addView(Glyph(context, Symbol.Arrow, Ink.ground), lp(27, 27))
        idle.addView(button, lp(-1, 58))

        active.gap(16)
        active.addView(stageTop)
        active.addView(counter)
        active.addView(total)
        active.gap(8)
        active.addView(caption("ELAPSED"))
        active.addView(elapsed)
        active.gap(9)
        active.addView(timeline, lp(-1, 27))
        active.gap(10)
        chip.background = context.surface(Ink.lime, 14)
        chip.pad(15, 5)
        chip.addView(ratio)
        chip.addView(chipCaption.apply { setPadding(d(12), 0, 0, 0) }, lp(0, -2, 1f))
        active.addView(chip, lp(-1, -2))
        chip.visibility = GONE
        active.addView(notice, lp(-1, -2))
        notice.visibility = GONE
        active.gap(10)
        active.addView(line(), lp(-1, 1))
        val heading = box(true)
        heading.addView(caption("TRANSCRIPT").apply { setTextColor(Ink.lime) })
        heading.addView(
            source.apply {
                setSingleLine()
                ellipsize = android.text.TextUtils.TruncateAt.MIDDLE
                gravity = Gravity.END
                setPadding(d(10), 0, 0, 0)
            },
            lp(0, -2, 1f),
        )
        active.addView(heading, lp(-1, 38))
        active.addView(reader, lp(-1, 0, 1f))
        active.addView(tokenTime.apply { setPadding(0, d(4), 0, d(4)) })
        tokenTime.visibility = GONE
        active.addView(panel)
        panel.visibility = GONE
        panel.addView(line(), lp(-1, 1))
        panel.gap(8)
        val field =
            box(true).apply {
                pad(10, 0)
                background = context.surface(Ink.panel, 13, Ink.border)
            }
        field.addView(Glyph(context, Symbol.Search, Ink.lime), lp(25, 25))
        search.apply {
            hint = "Find a word"
            contentDescription = "Search transcript"
            setSingleLine()
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            imeOptions = EditorInfo.IME_ACTION_SEARCH
            textSize = 17f
            setTextColor(Ink.paper)
            setHintTextColor(Ink.dim)
            background = null
            setPadding(d(8), 0, d(4), 0)
            isSoundEffectsEnabled = false
            addTextChangedListener(
                object : TextWatcher {
                    override fun beforeTextChanged(
                        s: CharSequence?,
                        start: Int,
                        count: Int,
                        after: Int,
                    ) {}

                    override fun afterTextChanged(s: Editable?) {}

                    override fun onTextChanged(
                        s: CharSequence?,
                        start: Int,
                        before: Int,
                        count: Int,
                    ) {
                        if (!automatic) cancelQuery()
                        showHits(s?.toString().orEmpty())
                    }
                }
            )
            setOnEditorActionListener { _, action, _ ->
                if (action == EditorInfo.IME_ACTION_SEARCH) {
                    hits.firstOrNull()?.let(::seek)
                    true
                } else false
            }
        }
        field.addView(search, lp(0, 46, 1f))
        field.addView(matchCount)
        panel.addView(field)
        hitsRow.layoutManager = LinearLayoutManager(context, RecyclerView.HORIZONTAL, false)
        hitsRow.adapter = chips
        hitsRow.itemAnimator = null
        panel.addView(hitsRow, lp(-1, 42))
        hitsRow.visibility = GONE
    }

    fun paddingForBars(left: Int, top: Int, right: Int, bottom: Int, imeVisible: Boolean = false) {
        keyboardVisible = imeVisible
        if (complete) chip.visibility = if (imeVisible) GONE else VISIBLE
        timeline.visibility = if (imeVisible) GONE else VISIBLE
        setPadding(left + d(22), top, right + d(22), bottom + d(12))
    }

    fun status(value: String) {
        if (idle.visibility == VISIBLE) message.text = value
        else {
            notice.text = value
            notice.visibility = if (value.isBlank()) GONE else VISIBLE
        }
    }

    fun chooseRecording(value: String = "On-device transcription") {
        cancelQuery()
        complete = false
        working = false
        rolling?.cancel()
        removeCallbacks(ticker)
        readyPage.visibility = GONE
        active.visibility = GONE
        idle.visibility = VISIBLE
        transcribe.setOnClickListener(null)
        requestFocus()
        status(value)
    }

    fun ready(name: String, length: Double?, onStart: () -> Unit) {
        chooseRecording()
        recording.text =
            java.io
                .File(name)
                .nameWithoutExtension
                .replace('-', ' ')
                .replaceFirstChar { it.titlecase(Locale.ROOT) }
                .ifBlank { "Recording" }
        recordingLength.text = length?.let { duration(it).removePrefix("0") } ?: "Duration unknown"
        idle.visibility = GONE
        readyPage.visibility = VISIBLE
        readyPage.scrollTo(0, 0)
        transcribe.setOnClickListener { onStart() }
    }

    fun begin(name: String, length: Double?) {
        readyPage.visibility = GONE
        cancelQuery()
        rolling?.cancel()
        removeCallbacks(ticker)
        tickStart = 0
        working = true
        complete = false
        source.text = name
        totalSeconds = length
        body = ""
        words = emptyList()
        hits = emptyList()
        idle.visibility = GONE
        active.visibility = VISIBLE
        panel.visibility = GONE
        chip.visibility = GONE
        tokenTime.visibility = GONE
        notice.visibility = GONE
        stageTop.text = "TRANSCRIBED"
        search.setText("")
        requestFocus()
        displayed = 0.0
        counter.text = duration(0.0)
        elapsed.text = seconds(0.0)
        total.text = length?.let { "of " + duration(it) } ?: "of unknown duration"
        reader.content(body, words, false)
        timeline.update(words, 0.0, length)
    }

    fun timingStarted() {
        tickStart = SystemClock.elapsedRealtime()
        removeCallbacks(ticker)
        post(ticker)
        status("")
    }

    fun progress(text: String, index: List<Word>, done: Double, ms: Double) {
        if (!working) return
        body = text
        words = index
        notice.visibility = GONE
        reader.content(body, words, true)
        timeline.update(words, done, totalSeconds)
        elapsed.text = seconds(ms)
        rolling?.cancel()
        rolling =
            ValueAnimator.ofFloat(displayed.toFloat(), done.toFloat()).apply {
                duration = 180
                addUpdateListener {
                    displayed = (it.animatedValue as Float).toDouble()
                    counter.text = duration(displayed)
                }
                start()
            }
    }

    fun finish(
        text: String,
        index: List<Word>,
        audio: Double,
        ms: Double,
        speed: Double,
        backend: String,
        animate: Boolean = true,
    ) {
        working = false
        complete = true
        removeCallbacks(ticker)
        rolling?.cancel()
        notice.visibility = GONE
        body = text
        words = index
        totalSeconds = audio
        displayed = audio
        reader.content(body, words, false)
        stageTop.text = "TRANSCRIBED"
        counter.text = duration(audio)
        total.text = "of " + duration(audio)
        elapsed.text = seconds(ms)
        timeline.update(words, audio, audio)
        chip.visibility = if (keyboardVisible) GONE else VISIBLE
        ratio.text = String.format(Locale.US, "%.1f×", speed)
        chipCaption.text = "real time\n" + backend
        panel.visibility = VISIBLE
        if (animate) {
            chip.alpha = 0f
            chip.scaleX = .94f
            chip.scaleY = .94f
            chip.animate().alpha(1f).scaleX(1f).scaleY(1f).setDuration(250).start()
            panel.translationY = d(48).toFloat()
            panel.animate().translationY(0f).setDuration(250).start()
        }
        search.showSoftInputOnFocus = false
        search.requestFocus()
        search.showSoftInputOnFocus = true
        showHits(search.text.toString())
    }

    fun fail(value: String) {
        chooseRecording(value)
    }

    private fun seconds(ms: Double) = String.format(Locale.US, "%.1f s", ms / 1000)

    private fun showHits(term: String) {
        hits = findHits(body, words, term)
        reader.mark(hits)
        chips.notifyDataSetChanged()
        hitsRow.visibility = if (hits.isEmpty()) GONE else VISIBLE
        matchCount.text =
            if (term.isBlank()) "" else "${hits.size} " + if (hits.size == 1) "hit" else "hits"
    }

    fun queueQuery(term: String) {
        cancelQuery()
        if (!complete) return
        automatic = true
        search.setText("")
        automatic = false
        var end = 0
        val firstDelay = if (panel.translationY != 0f) 250L else 80L
        var scheduled = android.os.SystemClock.uptimeMillis() + firstDelay
        val step =
            object : Runnable {
                override fun run() {
                    if (end < term.length) {
                        end = term.offsetByCodePoints(end, 1)
                        automatic = true
                        search.setText(term.substring(0, end))
                        search.setSelection(end)
                        automatic = false
                        scheduled += 80
                        postDelayed(
                            this,
                            (scheduled - android.os.SystemClock.uptimeMillis()).coerceAtLeast(0),
                        )
                    } else {
                        queryTask = null
                        chips.selectFirst()
                    }
                }
            }
        queryTask = step
        postDelayed(step, firstDelay)
    }

    private fun cancelQuery() {
        queryTask?.let(::removeCallbacks)
        queryTask = null
    }

    private fun seek(word: Word) {
        cancelQuery()
        reader.activate(word, true)
        tokenTime.text = "${position(word.seconds)}   ·   ${body.substring(word.start,word.end)}"
        tokenTime.visibility = VISIBLE
        onSeek(word)
    }

    fun clockAt(sample: Long) {
        val i = words.binarySearchBy(sample) { it.sample }
        val k = if (i >= 0) i else -i - 2
        if (k in words.indices) reader.activate(words[k], false)
    }

    override fun onDetachedFromWindow() {
        cancelQuery()
        removeCallbacks(ticker)
        rolling?.cancel()
        super.onDetachedFromWindow()
    }

    private inner class HitHolder(val chip: TextView) : RecyclerView.ViewHolder(chip)

    private inner class HitChips : RecyclerView.Adapter<HitHolder>() {
        override fun getItemCount() = hits.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): HitHolder {
            val chip =
                label(12f, Ink.lime, mono).apply {
                    background = context.surface(Ink.shadow, 20, Ink.border)
                    gravity = Gravity.CENTER
                    setPadding(d(11), 0, d(11), 0)
                    layoutParams =
                        RecyclerView.LayoutParams(-2, d(31)).apply { setMargins(0, d(7), d(6), 0) }
                }
            return HitHolder(chip)
        }

        override fun onBindViewHolder(holder: HitHolder, position: Int) {
            val word = hits[position]
            holder.chip.text = position(word.seconds)
            holder.chip.setOnClickListener { seek(word) }
        }

        fun selectFirst() {
            val first = hits.firstOrNull() ?: return
            val holder = hitsRow.findViewHolderForAdapterPosition(0)
            if (holder != null) holder.itemView.performClick() else seek(first)
        }
    }
}
