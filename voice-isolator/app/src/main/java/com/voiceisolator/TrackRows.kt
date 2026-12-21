package com.voiceisolator

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import com.voiceisolator.host.Waveform
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.roundToInt

enum class Track(val label: String, val color: Int) {
    ORIGINAL("Original", 0xffff686d.toInt()),
    VOICE("Voice", 0xff5eacff.toInt()),
    REMOVED("Removed", 0xffb6b7c1.toInt())
}

/** A change of width or audio invalidates the envelopes. Moving the playhead only redraws the active row. */
internal class TrackRows(context: Context) : LinearLayout(context) {
    companion object {
        // Decode one file at a time, independently of native setup and inference.
        val waveformWorker = Executors.newSingleThreadExecutor()
    }

    var afterPreview: (() -> Unit)? = null
    var onError: (String) -> Unit = {}
    var onListen: (Track) -> Unit = {}
    private val density = resources.displayMetrics.density
    private fun dp(value: Int) = (value * density).roundToInt()
    private val main = Handler(Looper.getMainLooper())
    private var takeId: UUID? = null
    private var count = 0
    @Volatile private var generation = 0
    private var columns = 0
    private val rows = Track.entries.map { track ->
        Row(track).apply { setOnClickListener { onListen(track) } }
    }

    init {
        orientation = VERTICAL
        rows.forEachIndexed { index, row ->
            addView(row, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                if (index > 0) topMargin = dp(10)
            })
        }
    }

    fun availability(enabled: Boolean) {
        rows.forEach { it.isEnabled = enabled }
    }

    fun show(id: UUID?, result: Boolean = false) {
        generation++
        afterPreview = null
        takeId = id
        count = if (id == null) 0 else if (result) rows.size else 1
        columns = 0
        rows.forEachIndexed { index, row ->
            row.visibility = if (index < count) VISIBLE else GONE
            row.wave.update(null, 1f)
            row.position(null)
        }
        requestLayout()
    }

    fun playhead(track: Track?, fraction: Float?) {
        rows.forEach { it.position(if (it.track == track) fraction else null) }
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        val width = rows.first().wave.width
        val id = takeId ?: return
        if (width <= 0 || columns == width) return
        columns = width
        val request = ++generation
        requestWaveform(id, count, width, request)
    }

    private fun requestWaveform(id: UUID, size: Int, width: Int, request: Int) {
        waveformWorker.execute {
            if (request != generation) return@execute
            val take = TakeFiles(context.filesDir, id)
            val data = try {
                Waveform.fromFiles(Track.entries.take(size).map(take::file), width)
            } catch (e: Exception) {
                null
            }
            main.post {
                if (request != generation) return@post
                if (data == null) onError("Could not read the WAV files for the waveform.")
                else data.tracks.forEachIndexed { index, values ->
                    rows[index].wave.update(values, data.peak)
                }
                // Give Original a frame before model setup, including a fast cached setup.
                afterPreview?.let { start ->
                    afterPreview = null
                    postOnAnimation { main.post { if (takeId == id) start() } }
                }
            }
        }
    }

    private inner class Row(val track: Track) : LinearLayout(context) {
        val wave = Wave(track.color)
        private val surface = GradientDrawable().apply { cornerRadius = dp(18).toFloat() }
        private val button = object : View(context) {
            private val ink = Paint(Paint.ANTI_ALIAS_FLAG)
            private val triangle = Path().apply {
                moveTo(-4.5f, -7f)
                lineTo(7.5f, 0f)
                lineTo(-4.5f, 7f)
                close()
            }
            override fun onDraw(canvas: Canvas) {
                canvas.save()
                canvas.translate(width / 2f, height / 2f)
                canvas.scale(density, density)
                ink.color = track.color
                canvas.drawCircle(0f, 0f, 17f, ink)
                ink.color = StudioScreen.night
                if (this@Row.isSelected) canvas.drawRoundRect(-6f, -6f, 6f, 6f, 1.5f, 1.5f, ink)
                else canvas.drawPath(triangle, ink)
                canvas.restore()
            }
        }

        init {
            orientation = VERTICAL
            isFocusable = true
            isSoundEffectsEnabled = false
            background = surface
            setPadding(dp(14), dp(4), dp(14), dp(10))
            val header = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
            header.addView(TextView(context).apply {
                text = track.label
                textSize = 23f
                setTextColor(StudioScreen.paper)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            header.addView(button, LayoutParams(dp(36), dp(48)))
            addView(header)
            addView(wave, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
            position(null)
        }

        fun position(fraction: Float?) {
            val playing = fraction != null
            if (isSelected != playing || contentDescription == null) {
                isSelected = playing
                contentDescription = if (playing) "Stop ${track.label}" else "Play ${track.label}"
                surface.setColor(if (playing) 0xff39333e.toInt() else StudioScreen.panel)
                surface.setStroke(if (playing) dp(2) else 0, track.color)
                button.invalidate()
            }
            if (wave.head != fraction) {
                wave.head = fraction
                wave.invalidate()
            }
        }
    }

    private inner class Wave(private val color: Int) : View(context) {
        private val ink = Paint()
        private var values: Waveform.Columns? = null
        private var scale = 1f
        var head: Float? = null

        fun update(columns: Waveform.Columns?, peak: Float) {
            values = columns
            scale = peak
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            val data = values ?: return
            val mid = height / 2f
            val gain = (mid - 1f) / scale
            ink.color = 0x22ffffff
            ink.strokeWidth = density / 2f
            for (i in 1..3) {
                val x = width * i / 4f
                canvas.drawLine(x, 0f, x, height.toFloat(), ink)
            }
            ink.color = color
            for (x in data.min.indices) {
                canvas.drawRect(x.toFloat(), mid - data.max[x] * gain - .5f,
                    x + 1f, mid - data.min[x] * gain + .5f, ink)
            }
            head?.let {
                ink.color = StudioScreen.gold
                ink.strokeWidth = 2 * density
                canvas.drawLine(it * width, 0f, it * width, height.toFloat(), ink)
            }
        }
    }
}
