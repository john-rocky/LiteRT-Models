package com.voiceisolator

import android.content.Context
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.os.SystemClock
import android.text.TextUtils
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.*
import java.io.File
import java.util.Locale
import java.util.UUID
import kotlin.math.roundToInt

/** Production layout, also drawn by the native-graphics JVM previews. */
class StudioScreen(context: Context) : ViewGroup(context) {
    companion object {
        val gold = 0xffffcc70.toInt()
        val paper = 0xfff9f5ee.toInt()
        val disabled = 0xff827d89.toInt()
        val muted = 0xffcbc4cd.toInt()
        val night = 0xff121017.toInt()
        val panel = 0xff27222b.toInt()
    }

    val picture = Spectrogram(context)
    var hideTiming = false
        set(value) {
            if (field == value) return
            field = value
            picture.setTimingHidden(value, phase == Phase.IDLE)
            if (phase == Phase.RESULT) setResultText(requireNotNull(finalMs))
        }

    var onMenu: () -> Unit = {}
    var onAction: () -> Unit = {}
    var onListen: (Track) -> Unit
        get() = rows.onListen
        set(value) { rows.onListen = value }

    private val mast = stack()
    private val sample = label(13, muted)
    private val card = stack()
    private val title = label(34, paper, true)
    private val detail = label(20, muted)
    private val footer = stack()
    private val rows = TrackRows(context)
    private var takeId: UUID? = null
    // Opening a selection and assigning its UUID can happen during one tap.
    private var selection = 0
    private var backend = ""
    private var rowsTop = 0
    // A disabled control cannot dispatch a normal click. A tap during setup
    // may still request one deferred isolation for the displayed take.
    private val action = object : LinearLayout(context) {
        private var waitingFor: Int? = null
        private val earlyTap = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(e: MotionEvent) = true
            override fun onSingleTapUp(e: MotionEvent): Boolean {
                if (waitingFor == selection && phase == Phase.IDLE) onAction()
                return true
            }
        })

        override fun dispatchTouchEvent(event: MotionEvent): Boolean {
            if (event.actionMasked == MotionEvent.ACTION_DOWN) {
                waitingFor = if (!isEnabled && phase == Phase.IDLE) selection else null
            }
            return if (waitingFor != null) earlyTap.onTouchEvent(event) else super.dispatchTouchEvent(event)
        }
    }
    private val icon = Mark(context, "brand", night)
    private val actionName = label(18, night, true)
    private val status = label(13, paper)
    private var startNs = 0L
    private var finalMs: Double? = null
    private var sourceName = ""
    private var inputSeconds = 0.0
    private enum class Phase { IDLE, WORKING, RESULT }
    private var phase = Phase.IDLE
    private var chartLeft = 0
    private var chartTop = 0
    private var footerTop = 0

    private fun dp(n: Int) = (n * resources.displayMetrics.density).roundToInt()
    private fun stack() = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
    private fun label(size: Int, color: Int, bold: Boolean = false) = TextView(context).apply {
        textSize = size.toFloat()
        setTextColor(color)
        typeface = Typeface.create(if (bold) "sans-serif-medium" else "sans-serif", Typeface.NORMAL)
        includeFontPadding = false
    }
    private fun badge(fill: Int, radius: Int) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(radius).toFloat()
    }
    private fun touch(view: View, name: String, onClick: () -> Unit) {
        view.isSoundEffectsEnabled = false
        view.isFocusable = true
        view.contentDescription = name
        view.setOnClickListener { onClick() }
    }
    private fun lp(w: Int, h: Int) = LinearLayout.LayoutParams(if (w < 0) w else dp(w), if (h < 0) h else dp(h))
    private fun View.pad(x: Int, y: Int) = setPadding(dp(x), dp(y), dp(x), dp(y))

    private val timer = object : Runnable {
        override fun run() {
            if (phase != Phase.WORKING || hideTiming) return
            val elapsed = finalMs ?: (SystemClock.elapsedRealtimeNanos() - startNs) / 1e6
            title.text = String.format(Locale.US, "%.1f s", elapsed / 1000)
            if (finalMs == null) postDelayed(this, 80)
        }
    }
    init {
        setBackgroundColor(night)
        addView(picture)
        rows.onError = { if (status.text.isEmpty()) message(it) }
        addView(rows)
        addView(mast)
        addView(footer)
        mast.setBackgroundColor(night)
        mast.pad(16, 8)
        mast.addView(sample)
        sampleLabel(null)
        val header = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
        header.addView(Mark(context, "brand", gold), lp(29, 29))
        header.addView(label(17, paper, true).apply { text = "Voice Isolator"; pad(9, 0) },
            LinearLayout.LayoutParams(0, -2, 1f))
        header.addView(Mark(context, "menu", paper).apply {
            background = badge(panel, 24)
            touch(this, "Recording options") { onMenu() }
        }, lp(48, 48))
        mast.addView(header)
        card.pad(16, 12)
        card.background = badge(panel, 16)
        title.letterSpacing = -.035f
        card.addView(title)
        detail.setPadding(0, dp(3), 0, 0)
        card.addView(detail)
        mast.addView(card, lp(-1, -2).apply { topMargin = dp(8) })

        footer.gravity = Gravity.CENTER
        action.gravity = Gravity.CENTER
        action.addView(icon, lp(40, 40))
        actionName.gravity = Gravity.CENTER
        action.addView(actionName, lp(-2, -2))
        touch(action, "Isolate voice") { onAction() }
        footer.addView(action)
        status.gravity = Gravity.CENTER
        status.pad(10, 4)
        status.background = badge(night, 14)
        status.accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE
        footer.addView(status, lp(-2, -2).apply { topMargin = dp(6) })
        idle()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        val height = MeasureSpec.getSize(heightMeasureSpec)
        val w = width - paddingLeft - paddingRight
        val h = height - paddingTop - paddingBottom
        val wide = w > h && h <= dp(540)
        val rail = if (wide) (w * .46f).roundToInt() else w
        fun exact(n: Int) = MeasureSpec.makeMeasureSpec(n.coerceAtLeast(0), MeasureSpec.EXACTLY)
        val wrap = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
        mast.measure(exact(rail), wrap)
        footer.measure(exact(rail), wrap)
        footerTop = h - footer.measuredHeight - dp(if (wide) 4 else 12)
        chartLeft = if (wide) rail else dp(16)
        chartTop = if (wide) dp(8) else mast.measuredHeight
        val available = (if (wide) h else footerTop) - chartTop - dp(12)
        val chartWidth = w - chartLeft - dp(16)
        val rowHeight = when {
            rows.visibility == GONE -> 0
            phase == Phase.RESULT -> available
            else -> (available / 2).coerceIn(dp(100), dp(190)).coerceAtMost(available)
        }
        rowsTop = chartTop + available - rowHeight
        rows.measure(exact(chartWidth), exact(rowHeight))
        val chartHeight = available - rowHeight - if (rowHeight > 0) dp(6) else 0
        picture.measure(exact(chartWidth), exact(chartHeight))
        setMeasuredDimension(width, height)
    }
    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        fun place(view: View, x: Int, y: Int) {
            val left = paddingLeft + x
            val top = paddingTop + y
            view.layout(left, top, left + view.measuredWidth, top + view.measuredHeight)
        }
        place(picture, chartLeft, chartTop)
        place(rows, chartLeft, rowsTop)
        place(mast, 0, 0)
        place(footer, 0, footerTop)
    }

    fun sampleLabel(text: String?) {
        sample.text = text
        sample.visibility = if (text.isNullOrEmpty()) GONE else VISIBLE
    }
    fun clearSource() {
        selection++
        sourceName = ""
        takeId = null
        inputSeconds = 0.0
        picture.source(null, 0.0)
        idle()
    }
    fun showSource(name: String, image: Bitmap?, id: UUID, seconds: Double, afterPreview: (() -> Unit)? = null) {
        sourceName = File(name).nameWithoutExtension.replace(Regex("[-_]+"), " ")
            .trim().replaceFirstChar { it.titlecase(Locale.getDefault()) }
        takeId = id
        inputSeconds = seconds
        picture.source(image, inputSeconds)
        idle()
        rows.afterPreview = afterPreview
    }
    fun message(text: String) {
        status.text = text
        status.visibility = if (text.isEmpty()) GONE else VISIBLE
    }
    fun availability(enabled: Boolean) {
        rows.availability(enabled)
        action.isEnabled = enabled
        action.isClickable = enabled
        action.isFocusable = enabled
        actionName.isEnabled = enabled
        icon.isEnabled = enabled
        action.background = badge(if (enabled) gold else disabled, 100)
    }
    private fun configureAction(name: String, ready: Boolean) {
        action.contentDescription = name
        actionName.text = name
        action.orientation = if (ready) LinearLayout.VERTICAL else LinearLayout.HORIZONTAL
        action.layoutParams = if (ready) lp(164, 164) else lp(142, 48)
        icon.kind = if (ready) "wave" else "send"
        icon.invalidate()
        icon.layoutParams = if (ready) lp(56, 56) else lp(32, 32)
        action.visibility = VISIBLE
    }
    fun idle() {
        removeCallbacks(timer)
        phase = Phase.IDLE
        picture.visibility = VISIBLE
        picture.reset()
        rows.show(takeId)
        rows.visibility = if (takeId == null) GONE else VISIBLE
        card.background = badge(panel, 16)
        card.pad(16, 12)
        detail.visibility = VISIBLE
        card.animate().cancel()
        card.alpha = 1f
        title.visibility = VISIBLE
        title.text = sourceName
        title.textSize = 28f
        title.maxLines = 2
        title.ellipsize = TextUtils.TruncateAt.END
        detail.textSize = 16f
        detail.text = Spectrogram.timeLabel(inputSeconds)
        card.visibility = if (sourceName.isEmpty()) GONE else VISIBLE
        configureAction("Isolate voice", true)
        availability(false)
        requestLayout()
    }
    fun utilityAction(name: String) { selection++; configureAction(name, true) }
    fun working(start: Long, backend: String) {
        phase = Phase.WORKING
        picture.visibility = VISIBLE
        card.background = badge(panel, 16)
        card.pad(16, 12)
        detail.visibility = VISIBLE
        startNs = start
        finalMs = null
        picture.reset()
        title.visibility = if (hideTiming) GONE else VISIBLE
        title.textSize = 54f
        detail.textSize = if (hideTiming) 34f else 18f
        detail.text = "Isolating voice"
        card.visibility = VISIBLE
        action.visibility = GONE
        rows.show(null)
        rows.visibility = GONE
        message(backend)
        timer.run()
        requestLayout()
    }
    fun finishTimer(ms: Double) {
        finalMs = ms
        removeCallbacks(timer)
        timer.run()
    }
    private fun setResultText(ms: Double) {
        val device = if (backend == "GPU") "on this phone's GPU" else "on the CPU"
        title.text = if (hideTiming) "Voice isolated · offline" else
            String.format(Locale.US, "%.1f s of audio in %.1f s · %s", inputSeconds, ms / 1000, device)
    }
    fun result(ms: Double, backend: String, animated: Boolean = true) {
        phase = Phase.RESULT
        removeCallbacks(timer)
        picture.visibility = GONE
        rows.show(requireNotNull(takeId), result = true)
        rows.visibility = VISIBLE
        card.background = null
        card.pad(0, 4)
        card.visibility = VISIBLE
        title.maxLines = Int.MAX_VALUE
        title.textSize = 16f
        title.visibility = VISIBLE
        detail.visibility = GONE
        finalMs = ms
        this.backend = backend
        setResultText(ms)
        if (animated) {
            card.alpha = 0f
            card.animate().alpha(1f).setDuration(250).start()
        }
        configureAction("Send", false)
        message("")
        availability(true)
        requestLayout()
    }
    fun playhead(track: Track?, fraction: Float?) {
        rows.playhead(track, fraction)
        if (phase != Phase.RESULT) picture.playhead(fraction)
    }
    override fun onDetachedFromWindow() {
        removeCallbacks(timer)
        super.onDetachedFromWindow()
    }
}

/** Small instrument and transport glyphs, drawn in the same units at any device density. */
private class Mark(context: Context, var kind: String, private val color: Int): View(context) {
    private val p=Paint(Paint.ANTI_ALIAS_FLAG)
    private val path=Path()
    override fun onDraw(c: Canvas) {
        val side=minOf(width,height).toFloat()
        c.save()
        c.translate((width-side)/2,(height-side)/2)
        c.scale(side/64,side/64)
        p.color=color
        p.strokeCap=Paint.Cap.ROUND
        p.strokeJoin=Paint.Join.ROUND
        p.style=Paint.Style.FILL
        when (kind) {
            "menu" -> {
                p.strokeWidth=2.2f
                c.drawLine(18f,26f,46f,26f,p); c.drawLine(18f,38f,46f,38f,p)
                c.drawCircle(27f,26f,3.8f,p); c.drawCircle(39f,38f,3.8f,p)
            }
            "brand" -> {
                c.drawRoundRect(1f,1f,63f,63f,18f,18f,p)
                p.color=StudioScreen.night
                wave(c,4.3f)
            }
            else -> {
                p.color = when {
                    !isEnabled -> StudioScreen.disabled
                    kind == "working" -> 0xff38303b.toInt()
                    else -> StudioScreen.gold
                }
                c.drawCircle(32f,32f,31f,p)
                p.color=if (kind=="working") StudioScreen.gold else StudioScreen.night
                if (kind=="send") {
                    path.rewind()
                    path.moveTo(18f,30f); path.lineTo(46f,18f); path.lineTo(36f,47f)
                    path.lineTo(29f,35f); path.close()
                    p.style=Paint.Style.STROKE; p.strokeWidth=2.5f
                    c.drawPath(path,p); c.drawLine(29f,35f,45f,19f,p)
                } else wave(c,2.8f)
            }
        }
        c.restore()
    }
    private fun wave(c: Canvas, stroke: Float) {
        p.strokeWidth=stroke
        c.drawLine(18f,29f,18f,35f,p); c.drawLine(25f,23f,25f,41f,p)
        c.drawLine(32f,16f,32f,48f,p); c.drawLine(39f,25f,39f,39f,p)
        c.drawLine(46f,29f,46f,35f,p)
    }
}
