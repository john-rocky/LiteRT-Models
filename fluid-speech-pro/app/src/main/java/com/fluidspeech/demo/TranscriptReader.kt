package com.fluidspeech.demo

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.os.SystemClock
import android.text.SpannableString
import android.text.Spanned
import android.text.TextPaint
import android.text.method.LinkMovementMethod
import android.text.style.BackgroundColorSpan
import android.text.style.ClickableSpan
import android.text.style.ForegroundColorSpan
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.view.OneShotPreDrawListener
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import java.util.Locale

internal fun duration(seconds: Double): String {
    val t = seconds.toLong().coerceAtLeast(0)
    return String.format(Locale.US, "%02d:%02d:%02d", t / 3600, t / 60 % 60, t % 60)
}

internal fun position(seconds: Double): String {
    val ms = (seconds * 1000).toLong()
    val t = duration(seconds)
    return (if (seconds < 3600) t.substring(3) else t) +
        String.format(Locale.US, ".%03d", ms % 1000)
}

private data class Passage(val first: Int, val last: Int, val start: Int, val end: Int)

internal class TranscriptReader(context: Context, private val select: (Word) -> Unit) :
    RecyclerView(context) {
    private var body = ""
    private var words: List<Word> = emptyList()
    private val passages = ArrayList<Passage>()
    private var marks = emptySet<Int>()
    private var sentence = IntRange.EMPTY
    private var freshFrom = Int.MAX_VALUE
    private var flashAt = 0L
    private var pulse: ValueAnimator? = null
    private var sentenceColor = Ink.shadow
    private var cursorRow = -1
    private val manager = LinearLayoutManager(context)
    private val rows = Rows()

    init {
        layoutManager = manager
        adapter = rows
        itemAnimator = null
        clipToPadding = false
        setPadding(0, 0, 0, context.dp(10))
        isVerticalScrollBarEnabled = false
    }

    fun content(text: String, index: List<Word>, streaming: Boolean) {
        freshFrom = if (streaming && text.startsWith(body)) body.length else Int.MAX_VALUE
        flashAt = SystemClock.uptimeMillis()
        body = text
        words = index
        pulse?.cancel()
        sentenceColor = Ink.shadow
        passages.clear()
        cursorRow = -1
        sentence = IntRange.EMPTY
        var first = 0
        for (i in index.indices) {
            val end = index.getOrNull(i + 1)?.start ?: text.length
            val boundary = text.substring(index[i].end, end).any { it in ".!?" }
            if ((boundary && i - first >= 13) || i - first >= 38 || i == index.lastIndex) {
                val start = if (first == 0) 0 else index[first].start
                var stop = end
                while (stop > start && text[stop - 1].isWhitespace()) stop--
                passages += Passage(first, i, start, stop)
                first = i + 1
            }
        }
        rows.notifyDataSetChanged()
        if (streaming && passages.isNotEmpty()) scrollToPosition(passages.lastIndex)
    }

    fun mark(hits: List<Word>) {
        marks = hits.mapTo(HashSet()) { it.start }
        rows.notifyDataSetChanged()
    }

    fun activate(word: Word, jump: Boolean) {
        val found =
            passages.binarySearch {
                when {
                    word.start < it.start -> 1
                    word.start >= it.end -> -1
                    else -> 0
                }
            }
        if (found < 0) return
        val passage = passages[found]
        var a = word.start
        while (a > passage.start && body[a - 1] !in ".!?") a--
        while (a < word.start && body[a].isWhitespace()) a++
        var b = word.end
        while (b < passage.end && body[b] !in ".!?") b++
        if (b < passage.end) b++
        val old = cursorRow
        val range = a until b
        if (range != sentence || jump) {
            cursorRow = found
            sentence = range
            if (old in passages.indices && old != found) rows.notifyItemChanged(old)
            rows.notifyItemChanged(found)
            if (jump || old != found) manager.scrollToPositionWithOffset(found, 0)
            pulse?.cancel()
            sentenceColor = Ink.shadow
            if (jump) {
                OneShotPreDrawListener.add(this) {
                    if (cursorRow == found && sentence == range) {
                        val holder = findViewHolderForAdapterPosition(found) as? Row
                        val layout = holder?.copy?.layout
                        if (holder != null && layout != null) {
                            val line = layout.getLineForOffset(word.start - passage.start)
                            val top =
                                holder.itemView.top + holder.copy.top + layout.getLineTop(line)
                            if (top > height - context.dp(44)) scrollBy(0, top - context.dp(25))
                        }
                        pulse =
                            ValueAnimator.ofArgb(Color.rgb(74, 92, 52), Ink.shadow).apply {
                                duration = 360
                                addUpdateListener {
                                    sentenceColor = it.animatedValue as Int
                                    val visible = findViewHolderForAdapterPosition(found) as? Row
                                    if (visible != null) rows.onBindViewHolder(visible, found)
                                }
                                start()
                            }
                    }
                }
            }
        }
    }

    private inner class Row(val line: LinearLayout, val time: TextView, val copy: TextView) :
        ViewHolder(line)

    private inner class Rows : Adapter<Row>() {
        override fun getItemCount() = passages.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Row {
            val line =
                LinearLayout(context).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, context.dp(8), 0, context.dp(10))
                    layoutParams = LayoutParams(-1, -2)
                }
            val time =
                TextView(context).apply {
                    textSize = 11f
                    typeface = Typeface.MONOSPACE
                    setTextColor(Ink.dim)
                    setPadding(0, context.dp(5), 0, 0)
                    includeFontPadding = false
                }
            val copy =
                TextView(context).apply {
                    textSize = 18f
                    typeface = Typeface.SERIF
                    setTextColor(Ink.paper)
                    setLineSpacing(context.dp(3).toFloat(), 1f)
                    includeFontPadding = false
                    movementMethod = LinkMovementMethod.getInstance()
                    highlightColor = Color.TRANSPARENT
                }
            line.addView(time, LinearLayout.LayoutParams(context.dp(64), -2))
            line.addView(copy, LinearLayout.LayoutParams(0, -2, 1f))
            return Row(line, time, copy)
        }

        override fun onBindViewHolder(h: Row, pos: Int) {
            val para = passages[pos]
            val clock = duration(words[para.first].seconds)
            h.time.text = if (clock.startsWith("00:")) clock.substring(3) else clock
            val text = SpannableString(body.substring(para.start, para.end))
            fun span(value: Any, a: Int, b: Int) {
                val from = (a - para.start).coerceAtLeast(0)
                val to = (b - para.start).coerceAtMost(text.length)
                if (from < to) text.setSpan(value, from, to, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
            if (pos == cursorRow)
                span(BackgroundColorSpan(sentenceColor), sentence.first, sentence.last + 1)
            for (i in para.first..para.last) {
                val word = words[i]
                val hit = word.start in marks
                if (hit) span(BackgroundColorSpan(Ink.lime), word.start, word.end)
                span(
                    object : ClickableSpan() {
                        override fun onClick(widget: View) = select(word)

                        override fun updateDrawState(ds: TextPaint) {
                            ds.isUnderlineText = false
                            ds.color = if (hit) Ink.ground else Ink.paper
                        }
                    },
                    word.start,
                    word.end,
                )
            }
            h.copy.animate().cancel()
            h.copy.alpha = 1f
            val age = SystemClock.uptimeMillis() - flashAt
            if (para.end > freshFrom && age < 650) {
                span(ForegroundColorSpan(Ink.lime), freshFrom, para.end)
                h.copy.postDelayed(
                    {
                        val current = h.bindingAdapterPosition
                        if (
                            passages.getOrNull(current) === para &&
                                SystemClock.uptimeMillis() - flashAt >= 650
                        )
                            notifyItemChanged(current)
                    },
                    651 - age,
                )
            }
            h.copy.text = text
        }
    }
}
