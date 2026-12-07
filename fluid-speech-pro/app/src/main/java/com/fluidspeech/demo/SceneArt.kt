package com.fluidspeech.demo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.view.View
import kotlin.math.*

internal object Ink {
    val ground = Color.rgb(16, 21, 20)
    val panel = Color.rgb(26, 34, 31)
    val border = Color.rgb(57, 71, 62)
    val dim = Color.rgb(168, 181, 169)
    val paper = Color.rgb(242, 245, 232)
    val lime = Color.rgb(205, 250, 116)
    val shadow = Color.rgb(36, 49, 38)
    val amber = Color.rgb(255, 205, 133)
}

internal fun Context.dp(value: Int) = (resources.displayMetrics.density * value).roundToInt()

internal fun Context.surface(color: Int, radius: Int = 0, line: Int? = null) =
    GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
        if (line != null) setStroke(dp(1), line)
    }

internal enum class Symbol {
    Brand,
    Settings,
    File,
    Arrow,
    Search,
    Check,
}

internal class Glyph(context: Context, private val symbol: Symbol, private val tint: Int) :
    View(context) {
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG)

    override fun onDraw(c: Canvas) {
        val size = min(width, height).toFloat()
        val side =
            when (symbol) {
                Symbol.Brand -> size * .67f
                Symbol.Settings -> size * .46f
                else -> size * .76f
            }
        c.save()
        c.translate((width - side) / 2, (height - side) / 2)
        c.scale(side / 24, side / 24)
        pen.color = tint
        pen.style = Paint.Style.STROKE
        pen.strokeWidth = 1.8f
        pen.strokeCap = Paint.Cap.ROUND
        pen.strokeJoin = Paint.Join.ROUND
        fun line(x: Int, y: Int, a: Int, b: Int) =
            c.drawLine(x.toFloat(), y.toFloat(), a.toFloat(), b.toFloat(), pen)
        when (symbol) {
            Symbol.Brand -> {
                pen.strokeWidth = 2.9f
                for ((i, high) in listOf(4, 8, 6, 10, 4).withIndex()) line(
                    3 + i * 4,
                    12 - high,
                    3 + i * 4,
                    12 + high,
                )
            }
            Symbol.Settings ->
                for ((i, x) in listOf(9, 16, 7).withIndex()) {
                    val y = 5 + i * 7
                    line(2, y, x - 3, y)
                    line(x + 3, y, 22, y)
                    c.drawCircle(x.toFloat(), y.toFloat(), 2.4f, pen)
                }
            Symbol.File -> {
                c.drawRoundRect(3f, 6f, 21f, 20f, 3f, 3f, pen)
                line(5, 6, 6, 3)
                line(6, 3, 12, 3)
                line(12, 3, 15, 6)
            }
            Symbol.Arrow -> {
                line(4, 12, 20, 12)
                line(14, 6, 20, 12)
                line(14, 18, 20, 12)
            }
            Symbol.Search -> {
                c.drawCircle(10f, 10f, 6f, pen)
                line(15, 15, 21, 21)
            }
            Symbol.Check -> {
                line(3, 12, 9, 18)
                line(9, 18, 21, 5)
            }
        }
        c.restore()
    }
}

/** Idle artwork illustrates a signal turning into lines of type. It carries no sample data. */
internal class CoverArt(context: Context) : View(context) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)

    override fun onDraw(c: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0 || h <= 0) return
        c.save()
        c.clipRect(0f, 0f, w, h)
        c.translate(w / 2, h / 2)
        val scale = min(w / 332f, h / 208f)
        c.scale(scale, scale)
        fun sheet(
            x: Float,
            y: Float,
            w: Float,
            h: Float,
            angle: Float,
            fill: Int,
            stroke: Int,
            body: () -> Unit,
        ) {
            c.save()
            c.translate(x, y)
            c.rotate(angle)
            val r = RectF(-w / 2, -h / 2, w / 2, h / 2)
            p.style = Paint.Style.FILL
            p.color = fill
            c.drawRoundRect(r, 9f, 9f, p)
            p.style = Paint.Style.STROKE
            p.color = stroke
            p.strokeWidth = 1f
            c.drawRoundRect(r, 9f, 9f, p)
            p.style = Paint.Style.FILL
            body()
            c.restore()
        }
        sheet(52f, 0f, 155f, 151f, 11f, 0xff28352a.toInt(), 0xff58624c.toInt()) {}
        sheet(36f, 5f, 154f, 159f, 5f, 0xffdce9bd.toInt(), 0xffdce9bd.toInt()) {
            p.color = 0xff384336.toInt()
            c.drawRoundRect(-56f, -57f, -25f, -52f, 2f, 2f, p)
            for (i in 0..8) {
                val y = -34f + i * 9f
                p.color = if (i in 3..4) 0xff597544.toInt() else 0xff7b886f.toInt()
                val end = floatArrayOf(51f, 48f, 27f, 54f, 41f, 14f, 53f, 36f, 19f)[i]
                c.drawRoundRect(-55f, y, end, y + 3.5f, 1.7f, 1.7f, p)
            }
        }
        sheet(-45f, 3f, 192f, 100f, -10f, Ink.lime, Ink.lime) {
            p.color = Ink.ground
            for (i in 0..46) {
                val x = -83f + i * 3.6f
                val envelope = exp(-((i - 15.0) / 11).pow(2)) + 0.73 * exp(-((i - 32.0) / 5).pow(2))
                val amplitude = (2 + envelope * (8 + 20 * abs(sin(i * 0.58)))).toFloat()
                c.drawRoundRect(x, -amplitude, x + 2.0f, amplitude, 1f, 1f, p)
            }
        }
        c.restore()
    }
}

/** Bars count timestamped words in equal intervals of the measured file duration. */
internal class WordTimeline(context: Context) : View(context) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private var values = IntArray(64)
    private var ratio = 0.0

    fun update(words: List<Word>, done: Double, total: Double?) {
        values = IntArray(64)
        val span = total?.takeIf { it > 0 } ?: done.takeIf { it > 0 } ?: 1.0
        words.forEach {
            values[(it.seconds / span * values.size).toInt().coerceIn(values.indices)]++
        }
        ratio = (done / span).coerceIn(0.0, 1.0)
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val step = width.toFloat() / values.size
        val highest = values.maxOrNull()?.coerceAtLeast(1) ?: 1
        for (i in values.indices) {
            val bar = max(context.dp(3).toFloat(), height * sqrt(values[i].toFloat() / highest))
            p.color = if (values[i] > 0) Ink.lime else Ink.border
            c.drawRoundRect(
                i * step,
                height - bar,
                i * step + step * .60f,
                height.toFloat(),
                step * .18f,
                step * .18f,
                p,
            )
        }
        if (ratio > 0 && ratio < 1) {
            p.color = Ink.paper
            c.drawRect(
                (ratio * width).toFloat(),
                0f,
                (ratio * width).toFloat() + context.dp(2),
                height.toFloat(),
                p,
            )
        }
    }
}
