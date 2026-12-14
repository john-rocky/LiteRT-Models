package com.voiceisolator

import android.content.Context
import android.graphics.*
import android.os.SystemClock
import android.view.View
import com.voiceisolator.host.Host
import java.util.Locale
import kotlin.math.*

/** All layers share the same FFT, coordinates and color scale, including during transitions. */
class Spectrogram(context: Context) : View(context) {
    private var hideTiming = false
    private val ink = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val bounds = RectF()
    private val plot = RectF()
    private val outline = Path()
    private val tickFont = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    private val density = resources.displayMetrics.density
    private val guides = intArrayOf(8000, 1000, 125)
    private var original: Bitmap? = null
    private data class Slice(val column: Int, val image: Bitmap, val at: Long)
    private val slices = mutableListOf<Slice>()
    private var seconds = 0.0
    private var blendStart = 1f
    private var blendEnd = 1f
    private var blendAt = 0L
    private var head: Float? = null
    private val sweepMs = 400L
    val revealEnd get() = slices.lastOrNull()?.let { it.at + sweepMs } ?: 0L

    fun source(image: Bitmap?, duration: Double) {
        original = image
        seconds = duration
        reset()
        describeRecording()
    }
    fun setTimingHidden(hidden: Boolean, showingSource: Boolean) {
        hideTiming = hidden
        if (showingSource) describeRecording()
        invalidate()
    }
    private fun describeRecording() {
        contentDescription = if (hideTiming) "Recording spectrogram" else "Recording spectrogram, %.1f seconds".format(Locale.US, seconds)
    }
    fun reset() {
        slices.clear()
        blendStart = 1f
        blendEnd = 1f
        head = null
        invalidate()
    }
    fun replace(start: Int, image: Bitmap) {
        slices.add(Slice(start, image, max(SystemClock.uptimeMillis(), revealEnd)))
        invalidate()
    }
    private fun blend(now: Long): Float {
        val t = ((now - blendAt)/200f).coerceIn(0f, 1f)
        return blendStart + (blendEnd - blendStart)*t
    }
    fun select(after: Boolean) {
        val now = SystemClock.uptimeMillis()
        blendStart = blend(now)
        blendEnd = if (after) 1f else 0f
        blendAt = now
        contentDescription = if (after) "Isolated voice spectrogram" else "Original recording spectrogram"
        invalidate()
    }
    fun playhead(fraction: Float?) {
        head = fraction?.coerceIn(0f, 1f)
        invalidate()
    }
    private fun d(n: Float) = n*density
    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        plot.set(0f,0f,w.toFloat(),max(1f,h-d(36f)))
        outline.reset()
        outline.addRoundRect(plot,d(16f),d(16f),Path.Direction.CW)
    }
    override fun onDraw(canvas: Canvas) {
        val now = SystemClock.uptimeMillis()
        val alpha = blend(now)
        val w = plot.width()
        val h = plot.height()
        canvas.save()
        canvas.clipPath(outline)
        canvas.drawColor(0xff100d18.toInt())
        ink.color = Color.WHITE
        original?.let { canvas.drawBitmap(it,null,plot,ink) }
        var beam = -1f
        for (slice in slices) {
            if (now < slice.at) break
            val t = ((now-slice.at)/sweepMs.toFloat()).coerceAtMost(1f)
            val left = w*slice.column/columns
            val right = w*(slice.column+slice.image.width)/columns
            val edge = left+(right-left)*t
            canvas.save()
            canvas.clipRect(left,0f,edge,h)
            bounds.set(left,0f,right,h)
            ink.color = Color.WHITE
            ink.alpha = (255*alpha).roundToInt()
            canvas.drawBitmap(slice.image,null,bounds,ink)
            canvas.restore()
            if (t < 1f) beam = edge
        }
        ink.strokeWidth = d(.65f)
        for (i in 1..3) {
            ink.color = 0x22ffe6c2
            canvas.drawLine(w*i/4,0f,w*i/4,h,ink)
        }
        ink.typeface = tickFont
        ink.textSize = d(10f)
        for (hz in guides) {
            val y = h*(1-ln(hz/40.0)/ln((Host.rate/2)/40.0)).toFloat()
            ink.color = 0x3cffe6c2
            canvas.drawLine(0f,y,w,y,ink)
            val label = if (hz>=1000) "${hz/1000}k" else hz.toString()
            val textWidth = ink.measureText(label)
            bounds.set(w-textWidth-d(20f),y-d(9f),w-d(4f),y+d(8f))
            ink.color = 0xcf1a101c.toInt()
            canvas.drawRoundRect(bounds,d(4f),d(4f),ink)
            ink.color = 0xffe4d5dc.toInt()
            canvas.drawText(label,w-textWidth-d(12f),y+d(3f),ink)
        }
        if (beam >= 0) {
            for (i in 8 downTo 1) {
                ink.color = Color.argb(10+(8-i)*2,255,210,124)
                canvas.drawRect(beam-d(i*2f),0f,beam+d(i.toFloat()),h,ink)
            }
            ink.color = 0xfffff4d7.toInt()
            canvas.drawRect(beam-d(1f),0f,beam+d(1f),h,ink)
        }
        head?.let {
            val x = (w*it).coerceIn(d(2f),max(d(2f),w-d(2f)))
            ink.color = 0x99201a17.toInt()
            ink.strokeWidth = d(4f)
            canvas.drawLine(x,0f,x,h,ink)
            ink.color = StudioScreen.gold
            ink.strokeWidth = d(1.6f)
            canvas.drawLine(x,0f,x,h,ink)
            canvas.drawCircle(x,d(5f),d(4.5f),ink)
        }
        canvas.restore()
        ink.color = 0x32eadde3
        ink.style = Paint.Style.STROKE
        ink.strokeWidth = d(1f)
        canvas.drawPath(outline,ink)
        ink.style = Paint.Style.FILL
        for (i in 0..32) {
            val x = w*i/32f
            ink.color = if (i%4==0) 0xff7c747e.toInt() else 0xff403940.toInt()
            canvas.drawLine(x,h+d(4f),x,h+d(if (i%4==0) 10f else 7f),ink)
        }
        if (!hideTiming) {
            ink.typeface = Typeface.MONOSPACE
            ink.textSize = d(11f)
            ink.color = 0xffbdb4be.toInt()
            canvas.drawText(timeLabel(0.0),0f,h+d(27f),ink)
            val end = timeLabel(seconds)
            canvas.drawText(end,w-ink.measureText(end),h+d(27f),ink)
        }
        if (now < revealEnd || (blendStart != blendEnd && now-blendAt < 200L)) postInvalidateOnAnimation()
    }

    companion object {
        fun timeLabel(seconds: Double): String {
            val total = seconds.roundToInt()
            return String.format(Locale.US,"%d:%02d",total/60,total%60)
        }

        const val columns = 640
        private const val rows = 280
        // Magma perceptual palette, dark low energy through light high energy.
        private val anchors = intArrayOf(0x000004,0x1c1044,0x4f127b,0x812581,0xb5367a,0xe55063,0xfb8761,0xfec287,0xfcfdbf)
        private val palette = IntArray(256) { n ->
            val p = n * (anchors.size-1) / 255.0
            val a = anchors[p.toInt()]
            val b = anchors[min(p.toInt()+1,anchors.lastIndex)]
            fun channel(shift: Int): Int {
                val v = (a shr shift) and 255
                return (v + (((b shr shift) and 255) - v) * (p-p.toInt())).roundToInt()
            }
            Color.rgb(channel(16),channel(8),channel(0))
        }
        private val bandEdge = IntArray(rows + 1) { r ->
            (40 * 600.0.pow(1-r.toDouble()/rows) * Host.fftSize / Host.rate)
                .roundToInt().coerceIn(0,Host.bins-1)
        }
        private val centerBin = DoubleArray(rows) { r ->
            40 * 600.0.pow(1-(r+0.5)/rows) * Host.fftSize / Host.rate
        }
        fun render(audio: FloatArray, first: Int = 0, end: Int = columns): Bitmap {
            val width = end - first
            val pixels = IntArray(width * rows)
            val re = DoubleArray(Host.fftSize)
            val im = DoubleArray(Host.fftSize)
            for (col in first until end) {
                Host.analyzeFrame(audio, ((audio.lastIndex.toLong() * col)/(columns-1)).toInt(), re, im)
                for (row in 0 until rows) {
                    val low = bandEdge[row+1]
                    val high = bandEdge[row]
                    val power = if (high-low <= 1) {
                        val bin = centerBin[row]
                        val k = bin.toInt().coerceAtMost(Host.bins-2)
                        val f = bin - k
                        (1-f)*(re[k]*re[k]+im[k]*im[k]) + f*(re[k+1]*re[k+1]+im[k+1]*im[k+1])
                    } else {
                        var peak = 0.0
                        for (k in low..high) peak = max(peak,re[k]*re[k]+im[k]*im[k])
                        peak
                    }
                    val db = 10 * log10(max(power / (512.0*512),1e-12))
                    pixels[row*width + col-first] = palette[((db + 80) * 255/72).toInt().coerceIn(0,255)]
                }
            }
            return Bitmap.createBitmap(pixels,width,rows,Bitmap.Config.ARGB_8888)
        }
    }
}
