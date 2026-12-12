package com.talkrehearsal.demo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import kotlin.math.min

internal const val INK = 0xff101512.toInt()
internal const val PAPER = 0xffecf1e6.toInt()
internal const val MUTED = 0xffb5c1b1.toInt()
internal const val LIME = 0xffcbf18b.toInt()

internal class RecordView(context: Context) : View(context) {
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ring = RectF()
    private val bars = FloatArray(45)
    private val labelFont = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    private var index = 0
    private var frames = 0
    var total = LIMIT
    var recording = false
        set(value) {
            field = value
            contentDescription = if (value) "Stop recording" else "Record a take"
            invalidate()
        }
    init {
        isFocusable = true
        isSoundEffectsEnabled = false
        contentDescription = "Record a take"
    }

    fun reset() {
        frames = 0
        index = 0
        bars.fill(0f)
        invalidate()
    }

    fun frame(samples: Int, peak: Float) {
        frames = samples
        bars[index] = peak
        index = (index + 1) % bars.size
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val unit = min(width.toFloat(), height.toFloat()) / 220f
        canvas.save()
        canvas.translate(width / 2f, height / 2f)
        canvas.scale(unit, unit)
        pen.style = Paint.Style.FILL
        pen.color = if (isEnabled) LIME else 0xff70825d.toInt()
        canvas.drawCircle(0f, 0f, 91f, pen)
        pen.style = Paint.Style.STROKE
        pen.strokeWidth = 3.5f
        pen.strokeCap = Paint.Cap.ROUND
        pen.color = 0xff344336.toInt()
        ring.set(-100f, -100f, 100f, 100f)
        canvas.drawOval(ring, pen)
        pen.color = LIME
        canvas.drawArc(ring, -90f, 360f * frames / total, false, pen)
        pen.style = Paint.Style.FILL
        pen.color = INK
        if (recording) canvas.drawRoundRect(-9f, -46f, 9f, -28f, 3f, 3f, pen)
        else canvas.drawCircle(0f, -36f, 9f, pen)
        pen.typeface = labelFont
        pen.textAlign = Paint.Align.CENTER
        pen.textSize = 24f
        canvas.drawText(if (recording) "Stop" else "Record", 0f, 4f, pen)
        pen.strokeWidth = 2f
        for (i in bars.indices) {
            val x = (i - bars.size / 2) * 2.5f
            val amplitude = 1f + 18f * bars[(i + index) % bars.size].coerceIn(0f, 1f)
            canvas.drawLine(x, 36f - amplitude, x, 36f + amplitude, pen)
        }
        canvas.restore()
    }
}
