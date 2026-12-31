package io.github.johnrocky.coverfirst

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewOutlineProvider
import android.view.animation.LinearInterpolator
import io.github.johnrocky.coverfirst.ocr.Box
import kotlin.math.hypot

class ScreenshotView(context: Context, attrs: AttributeSet) : View(context, attrs) {
    private val destination = RectF()
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val black = Paint().apply { color = Color.BLACK }
    private val barShape = Path()
    private var preview: Bitmap? = null
    private var sourceWidth = 1
    private var sourceHeight = 1
    private var scale = 1f
    private var bars = emptyList<Box>()
    private var elapsed = Long.MAX_VALUE
    private var animation: ValueAnimator? = null
    private var peek: ValueAnimator? = null
    /** How dark the bars are drawn here. The shared picture is painted elsewhere and is always solid. */
    var barAlpha = 255
        private set
    private var downX = 0f
    private var downY = 0f
    private var isTap = false
    private val touchPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var touchAlpha = 0f
    private var touchFade: ValueAnimator? = null
    var onWord: ((Float, Float) -> Unit)? = null

    init {
        clipToOutline = true
        outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                val bounds = Rect()
                destination.roundOut(bounds)
                outline.setRoundRect(bounds, 14f * resources.displayMetrics.density)
            }
        }
    }

    fun display(bitmap: Bitmap?, width: Int = 1, height: Int = 1) {
        animation?.removeAllListeners()
        animation?.cancel()
        animation = null
        elapsed = Long.MAX_VALUE
        touchFade?.cancel()
        touchAlpha = 0f
        preview = bitmap
        sourceWidth = width
        sourceHeight = height
        show(emptyList())
        fit()
    }

    private fun fit() {
        scale = minOf(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
        val x = (width - sourceWidth * scale) / 2
        val y = (height - sourceHeight * scale) / 2
        destination.set(x, y, width - x, height - y)
        invalidateOutline()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) = fit()

    fun show(boxes: List<Box>) {
        solid()
        bars = boxes
        invalidate()
    }

    fun reveal(boxes: List<Box>, finished: () -> Unit) {
        if (boxes.isEmpty()) return finished()
        elapsed = 0
        show(boxes)
        animation = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = (boxes.size - 1) * 90L + 120L
            interpolator = LinearInterpolator()
            addUpdateListener {
                elapsed = (it.animatedFraction * it.duration).toLong()
                invalidate()
            }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animator: android.animation.Animator) {
                    elapsed = Long.MAX_VALUE
                    invalidate()
                    finished()
                }
            })
            start()
        }
    }

    /** Lets the person read what is under the bars once, then they are solid again. */
    fun peek(finished: () -> Unit) {
        solid()
        if (bars.isEmpty()) return finished()
        peek = ValueAnimator.ofFloat(0f, 1f).apply {
            startDelay = 300
            duration = PEEK_MS
            interpolator = LinearInterpolator()
            addUpdateListener {
                barAlpha = peekAlpha((it.animatedFraction * PEEK_MS).toLong())
                invalidate()
            }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animator: android.animation.Animator) {
                    solid()
                    finished()
                }
            })
            start()
        }
    }

    /** Ends the look at once: the bars are solid. */
    fun solid() {
        peek?.removeAllListeners()
        peek?.cancel()
        peek = null
        barAlpha = 255
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val image = preview ?: return
        canvas.drawBitmap(image, null, destination, imagePaint)
        canvas.save()
        canvas.translate(destination.left, destination.top)
        canvas.scale(scale, scale)
        barShape.rewind()
        for ((i, b) in bars.withIndex()) {
            val progress = ((elapsed - i * 90L) / 120f).coerceIn(0f, 1f)
            if (progress == 0f) break
            barShape.addRect(b.x0.toFloat(), b.y0.toFloat(), b.x0 + b.width * progress, b.y1.toFloat(), Path.Direction.CW)
        }
        // One shape, so that two bars that touch are not darker where they meet.
        black.alpha = barAlpha
        canvas.drawPath(barShape, black)
        canvas.restore()
        if (touchAlpha > 0f) {
            touchPaint.color = Color.argb((150 * touchAlpha).toInt(), 0x1A, 0x73, 0xE8)
            canvas.drawCircle(downX, downY, 26f * resources.displayMetrics.density, touchPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled) return false
        // A swipe or a pinch must not take a bar away.
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                isTap = true
                touchFade?.cancel()
                touchAlpha = if (destination.contains(downX, downY)) 1f else 0f
                invalidate()
            }
            MotionEvent.ACTION_POINTER_DOWN, MotionEvent.ACTION_CANCEL -> isTap = false
        }
        if (hypot(event.x - downX, event.y - downY) > ViewConfiguration.get(context).scaledTouchSlop) isTap = false
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) fadeTouch()
        if (event.actionMasked == MotionEvent.ACTION_UP && isTap && destination.contains(event.x, event.y)) {
            onWord?.invoke((event.x - destination.left) / scale, (event.y - destination.top) / scale)
            performClick()
        }
        return true
    }

    /** The spot that was touched stays visible for a moment, so it is clear which line the tap changed. */
    private fun fadeTouch() {
        if (touchAlpha == 0f) return
        touchFade = ValueAnimator.ofFloat(1f, 0f).apply {
            duration = 450
            addUpdateListener {
                touchAlpha = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}
