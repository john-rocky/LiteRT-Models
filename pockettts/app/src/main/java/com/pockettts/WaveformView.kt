package com.pockettts

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View
import kotlin.math.*

class WaveformView(context: Context) : View(context) {
    private val peaks = ArrayList<Float>()
    private val ink = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xff4153ab.toInt()
    }

    fun clear() {
        peaks.clear()
        invalidate()
    }

    fun add(piece: FloatArray) {
        for (start in piece.indices step 240) {
            var peak = 0f
            for (i in start until min(start + 240, piece.size)) peak = max(peak, abs(piece[i]))
            peaks.add(peak)
        }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val mid = height / 2f
        val step = max(1, (peaks.size + 239) / 240)
        val pitch = width / 240f
        ink.strokeWidth = max(1f, pitch * .75f)

        for (i in peaks.indices step step) {
            var p = 0f
            for (j in i until min(i + step, peaks.size)) p = max(p, peaks[j])
            val dy = max(1f, mid * sqrt(min(1f, p)))
            val x = (i / step + .5f) * pitch
            canvas.drawLine(x, mid - dy, x, mid + dy, ink)
        }
    }
}
