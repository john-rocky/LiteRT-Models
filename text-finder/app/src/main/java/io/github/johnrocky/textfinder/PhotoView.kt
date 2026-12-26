package io.github.johnrocky.textfinder

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import android.view.ViewOutlineProvider
import io.github.johnrocky.textfinder.ocr.ReadLine
import kotlin.math.roundToInt

internal class PhotoView(
    context: Context,
    private val square: Boolean = false,
) : View(context) {
    private val density = resources.displayMetrics.density
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val destination = RectF()
    private var bitmap: Bitmap? = null
    private var sourceWidth = 1
    private var sourceHeight = 1
    private var lines = emptyList<ReadLine>()
    private var query = ""
    private var pending = false

    constructor(context: Context, photo: PhotoRead, query: String = "") : this(context) {
        bind(photo.preview, photo.width, photo.height, photo.page.lines, query, false)
    }

    init {
        contentDescription = context.getString(R.string.photo_description)
        outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) =
                outline.setRoundRect(0, 0, view.width, view.height, density * if (square) 10f else 16f)
        }
        clipToOutline = true
    }

    fun bind(bitmap: Bitmap?, width: Int, height: Int, lines: List<ReadLine>, query: String, pending: Boolean) {
        val sizeChanged = sourceWidth != width || sourceHeight != height
        this.bitmap = bitmap
        sourceWidth = width
        sourceHeight = height
        this.lines = lines
        this.query = query
        this.pending = pending
        if (sizeChanged && !square) requestLayout()
        invalidate()
    }

    fun setPreview(bitmap: Bitmap) {
        this.bitmap = bitmap
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        // Keep the whole photo on screen: cap the detail view at 60% of the screen height.
        val cap = (resources.displayMetrics.heightPixels * 0.6).roundToInt()
        val h = if (square) w else minOf(cap, maxOf(1, (w * sourceHeight.toDouble() / sourceWidth).roundToInt()))
        setMeasuredDimension(w, resolveSize(h, heightMeasureSpec))
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (square) canvas.drawColor(Color.rgb(226, 232, 232))
        val image = bitmap ?: return
        // A tile is filled by the middle of the photo; the open photo is shown whole.
        val scale = if (square) maxOf(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
        else minOf(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
        val w = sourceWidth * scale
        val h = sourceHeight * scale
        var x = (width - w) / 2
        var y = (height - h) / 2
        if (square && query.isNotEmpty()) lines.firstOrNull { matchesLine(it.text, query) }?.box?.let { b ->
            // Bring the found line into the tile.
            x = (width / 2f - (b.x0 + b.x1).toFloat() / 2 * scale).coerceIn(minOf(0f, width - w), 0f)
            y = (height / 2f - (b.y0 + b.y1).toFloat() / 2 * scale).coerceIn(minOf(0f, height - h), 0f)
        }
        destination.set(x, y, x + w, y + h)
        imagePaint.alpha = if (pending) 105 else 255
        canvas.drawBitmap(image, null, destination, imagePaint)
        for (line in lines) {
            val b = line.box
            val matched = query.isNotEmpty() && matchesLine(line.text, query)
            boxPaint.color = when {
                matched -> Color.rgb(255, 190, 0)
                query.isNotEmpty() -> Color.argb(85, 0, 220, 150)
                else -> Color.rgb(0, 220, 150)
            }
            boxPaint.strokeWidth = density * if (matched) 3f else if (square) 1.5f else 2f
            canvas.drawRect(x + b.x0 * scale, y + b.y0 * scale, x + b.x1 * scale, y + b.y1 * scale, boxPaint)
        }
    }
}
