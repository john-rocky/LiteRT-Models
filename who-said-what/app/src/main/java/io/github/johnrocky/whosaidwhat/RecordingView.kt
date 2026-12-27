package io.github.johnrocky.whosaidwhat

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.icu.text.BreakIterator
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import androidx.core.graphics.ColorUtils
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToInt

/** The colours of the eight people a recording can have. All are dark enough to be read as letters on a light ground. */
val PERSON_COLORS = intArrayOf(
    0xFF1D4ED8.toInt(), 0xFFBE185D.toInt(), 0xFF047857.toInt(), 0xFFB45309.toInt(),
    0xFF6D28D9.toInt(), 0xFFB91C1C.toInt(), 0xFF0E7490.toInt(), 0xFF4D7C0F.toInt(),
)

fun colorOf(who: Int) = PERSON_COLORS.getOrElse(who) { Color.DKGRAY }

internal fun initial(name: String): String? {
    if (name.isEmpty()) return null
    val letters = BreakIterator.getCharacterInstance()
    letters.setText(name)
    return name.substring(0, letters.next()).uppercase()
}

internal class RecordingLanes(val count: Int, val windowHeight: Float) {
    val greyHeight = minOf(340f, windowHeight * 0.42f)
    val greyHalf = greyHeight * (128f / 340f)
    private val currentSpacing = if (count <= 5) 44f else maxOf(27f, 202f / (count - 1))
    val spacing = if (count <= 1) currentSpacing
        else ((windowHeight * 0.45f - 128f) / (count - 1)).coerceIn(27f, currentSpacing)
    val height = if (count == 0) 68f else center(count - 1) + 28f

    fun center(lane: Int): Float = if (lane < 0) 34f else 100f + spacing * lane
}

class RecordingView(context: Context, attrs: AttributeSet?) : FrameLayout(context, attrs) {
    private val unit = resources.displayMetrics.density
    private val windowManager = context.getSystemService(WindowManager::class.java)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ink = context.getColor(R.color.ink)
    private val white = context.getColor(R.color.card)
    private val border = context.getColor(R.color.line)

    private var peaks = FloatArray(0)
    private var speakers = IntArray(0)
    private var bars = emptyMap<Int, FloatArray>()
    private var lanes = RecordingLanes(0, 832f)
    private var seeking = false
    private var split = 0f
        set(value) {
            if (field == 0f && value > 0f) seeking = false
            field = value
            for (i in 0 until childCount) {
                val mark = getChildAt(i)
                mark.alpha = split * opacity(i)
                mark.visibility = if (split > 0) VISIBLE else INVISIBLE
            }
            requestLayout()
            invalidate()
        }
    private var animation: ValueAnimator? = null

    var seconds = 0f
        private set
    var position = 0f
        set(value) { field = value; invalidate() }

    /** How much of the recording the model has taken in, 0..1, while it finds out who speaks when: up to there the wave is dark. */
    var listened = 0f
        set(value) { field = value; invalidate() }
    var onSeek: ((Int?, Float) -> Unit)? = null
    var onChoose: ((Int?) -> Unit)? = null

    init {
        setWillNotDraw(false)
        layoutDirection = LAYOUT_DIRECTION_LTR
    }

    fun show(seconds: Float, peaks: FloatArray = FloatArray(0)) {
        animation?.cancel()
        animation = null
        removeAllViews()
        speakers = IntArray(0)
        bars = emptyMap()
        seeking = false
        split = 0f
        this.peaks = peaks
        this.seconds = seconds
        position = 0f
        listened = 0f
    }

    fun showWave(peaks: FloatArray) {
        this.peaks = peaks
        invalidate()
    }

    fun showBars(bars: Map<Int, FloatArray>) {
        this.bars = bars
        invalidate()
    }

    fun showPieces(pieces: List<VoicePiece>, animate: Boolean) {
        seeking = false
        speakers = pieces.map { it.who }.distinct().sorted().toIntArray()

        removeAllViews()
        for (i in 0..speakers.size) {
            val who = speakers.getOrNull(i - 1)
            val mark = TextView(context).apply {
                gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_DIP, if (who == null) 12f else 14f)
                typeface = Typeface.DEFAULT_BOLD
                includeFontPadding = false
                background = GradientDrawable().apply { shape = GradientDrawable.OVAL }
                setOnClickListener { onChoose?.invoke(who) }
            }
            val size = (26 * unit).roundToInt()
            addView(mark, LayoutParams(size, size, Gravity.TOP or Gravity.START).apply {
                marginStart = (25 * unit).roundToInt()
            })
        }
        if (animate && ValueAnimator.areAnimatorsEnabled()) {
            animation?.cancel()
            split = 0f
            animation = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 600L
                addUpdateListener { split = it.animatedValue as Float }
                start()
            }
        } else split = if (animation?.isRunning == true) split else 1f
    }

    private var only: Int? = null

    fun labelMarks(only: Int?, names: Map<Int, String>, spoken: Map<Int, Double>) {
        this.only = only
        val total = spoken.values.sum()
        for (i in 0 until childCount) {
            val who = speakers.getOrNull(i - 1)
            val mark = getChildAt(i) as TextView
            if (who == null) {
                mark.text = context.getString(R.string.everyone)
                mark.contentDescription = mark.text
                mark.setTextColor(if (only == null) white else ink)
                (mark.background as GradientDrawable).setColor(if (only == null) ink else white)
            } else {
                val percent = if (total > 0) Math.round((spoken[who] ?: 0.0) / total * 100) else 0
                val name = names[who]
                mark.text = name?.let(::initial) ?: (who + 1).toString()
                mark.contentDescription = "${name ?: "Speaker ${who + 1}"}, $percent%"
                mark.setTextColor(white)
                (mark.background as GradientDrawable).setColor(colorOf(who))
            }
            mark.isSelected = who == only
            mark.alpha = split * opacity(i)
        }
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        fitLanes()
        for (i in 0 until childCount) {
            val mark = getChildAt(i)
            (mark.layoutParams as LayoutParams).topMargin = ((lanes.center(i - 1) - 13) * unit).roundToInt()
            mark.translationY = (center(i - 1) - lanes.center(i - 1)) * unit
        }
        val wanted = (mix(lanes.greyHeight, lanes.height) * unit).roundToInt()
        super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(wanted, MeasureSpec.EXACTLY))
    }

    private fun fitLanes() {
        val height = windowManager.currentWindowMetrics.bounds.height() / unit
        if (lanes.count != speakers.size || lanes.windowHeight != height) {
            lanes = RecordingLanes(speakers.size, height)
        }
    }

    override fun onDraw(canvas: Canvas) {
        val left = waveLeft()
        val right = waveRight()
        val step = (right - left) / maxOf(1, peaks.size)
        val bar = maxOf(unit, step * 0.68f)
        val middle = center(-1) * unit
        val edge = 8 * unit
        val radius = 16 * unit
        paint.color = white
        canvas.drawRoundRect(edge, 0f, width - edge, height.toFloat(), radius, radius, paint)
        paint.color = border
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = unit
        val inset = unit / 2
        canvas.drawRoundRect(edge + inset, inset, width - edge - inset, height - inset, radius, radius, paint)
        paint.style = Paint.Style.FILL

        // The bars get small in the first half of the move: the lanes part without lying on each other.
        val small = minOf(1f, split * 2.2f)
        paint.color = GREY
        drawBars(canvas, peaks, peaks.size, left, step, bar, middle, (lanes.greyHalf + (24f - lanes.greyHalf) * small) * unit)
        if (split == 0f && listened > 0f) {
            paint.color = HEARD
            val heard = ceil(listened * peaks.size).toInt().coerceIn(0, peaks.size)
            drawBars(canvas, peaks, heard, left, step, bar, middle, lanes.greyHalf * unit)
        }
        if (split > 0f) {
            val lane = minOf(18f, lanes.spacing / 2 - 2)
            val half = (lanes.greyHalf + (lane - lanes.greyHalf) * small) * unit
            for (i in speakers.indices) {
                val mid = center(i) * unit
                val opacity = opacity(i + 1)
                paint.color = LANE_LINE
                paint.alpha = (255 * split * opacity).toInt()
                canvas.drawRect(left, mid - unit / 2, right, mid + unit / 2, paint)
                paint.color = ColorUtils.blendARGB(HEARD, colorOf(speakers[i]), small)
                paint.alpha = (255 * opacity).roundToInt()
                bars[speakers[i]]?.let { drawBars(canvas, it, it.size, left, step, bar, mid, half, skipSilence = true) }
            }
        }

        val fraction = if (seconds > 0f) (position / seconds).coerceIn(0f, 1f) else 0f
        val x = left + (right - left) * fraction
        paint.color = ink
        canvas.drawRect(x - unit, 0f, x + unit, height.toFloat(), paint)
    }

    private fun drawBars(canvas: Canvas, peaks: FloatArray, end: Int, left: Float, step: Float, bar: Float, mid: Float, half: Float, skipSilence: Boolean = false) {
        for (i in 0 until end) if (!skipSilence || peaks[i] > 0f) {
            val x = left + i * step
            val r = maxOf(unit, peaks[i] * half)
            canvas.drawRect(x, mid - r, x + bar, mid + r, paint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val seek = onSeek ?: return false
        if (event.actionMasked == MotionEvent.ACTION_DOWN) seeking = true
        if (event.actionMasked == MotionEvent.ACTION_CANCEL) seeking = false
        if (event.actionMasked == MotionEvent.ACTION_UP && seeking) {
            seeking = false
            performClick()
            var lane = -1
            if (split > 0) {
                val y = event.y / unit
                var distance = abs(y - center(-1))
                for (i in speakers.indices) {
                    val next = abs(y - center(i))
                    if (next < distance) {
                        distance = next
                        lane = i
                    }
                }
            }
            val left = waveLeft()
            val fraction = ((event.x - left) / (waveRight() - left)).coerceIn(0f, 1f)
            seek(speakers.getOrNull(lane), fraction * seconds)
        }
        return true
    }

    override fun performClick(): Boolean = super.performClick()

    private fun opacity(mark: Int): Float = if (mark == 0 || only == null || speakers[mark - 1] == only) 1f else 0.22f

    private fun center(lane: Int) = mix(lanes.greyHeight / 2, lanes.center(lane))
    private fun mix(from: Float, to: Float) = from + (to - from) * split
    private fun waveLeft() = mix(18f, 52f) * unit
    private fun waveRight() = maxOf(waveLeft() + unit, width - 18 * unit)

    private companion object {
        const val GREY = 0xFF8A8D93.toInt()
        const val HEARD = 0xFF3F434B.toInt()
        const val LANE_LINE = 0xFFECEAE4.toInt()
    }
}
