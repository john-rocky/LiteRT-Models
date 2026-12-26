package io.github.johnrocky.whosaidwhat

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View

/** The colours of the eight people a recording can have. All are dark enough to be read as letters on a light ground. */
val PERSON_COLORS = intArrayOf(
    0xFF1D4ED8.toInt(), 0xFFBE185D.toInt(), 0xFF047857.toInt(), 0xFFB45309.toInt(),
    0xFF6D28D9.toInt(), 0xFFB91C1C.toInt(), 0xFF0E7490.toInt(), 0xFF4D7C0F.toInt(),
)

fun colorOf(who: Int) = PERSON_COLORS.getOrElse(who) { Color.DKGRAY }

/** The whole recording as one band: who speaks when, and where the playing is. A touch goes to that place. */
class BandView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    class Piece(val start: Float, val end: Float, val who: Int)

    var seconds = 1f
    var pieces = emptyList<Piece>()
        set(value) { field = value; invalidate() }

    /** The one person shown in full colour, or nobody in particular. */
    var only: Int? = null
        set(value) { field = value; invalidate() }

    /** Where the playing is, in seconds, or below 0 for nowhere. */
    var position = -1f
        set(value) { field = value; invalidate() }
    var onSeek: ((Float) -> Unit)? = null

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shape = Path()
    private val unit = resources.displayMetrics.density

    override fun onDraw(canvas: Canvas) {
        val top = 7 * unit
        val bottom = height - 7 * unit
        canvas.save()
        shape.rewind()
        shape.addRoundRect(RectF(0f, top, width.toFloat(), bottom), 6 * unit, 6 * unit, Path.Direction.CW)
        canvas.clipPath(shape)
        canvas.drawColor(context.getColor(R.color.line))
        for (p in pieces) {
            paint.color = colorOf(p.who)
            paint.alpha = if (only == null || only == p.who) 255 else 40
            canvas.drawRect(p.start / seconds * width, top, maxOf(p.end / seconds * width, p.start / seconds * width + unit), bottom, paint)
        }
        canvas.restore()
        if (position >= 0) {
            val x = (position / seconds * width).coerceIn(2 * unit, width - 2 * unit)
            paint.color = context.getColor(R.color.ink)
            canvas.drawRoundRect(x - 2 * unit, unit, x + 2 * unit, height - unit, 2 * unit, 2 * unit, paint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val seek = onSeek ?: return false
        if (event.action == MotionEvent.ACTION_DOWN) return true
        if (event.action == MotionEvent.ACTION_UP) {
            performClick()
            seek((event.x / width).coerceIn(0f, 1f) * seconds)
        }
        return true
    }

    override fun performClick(): Boolean = super.performClick()
}
