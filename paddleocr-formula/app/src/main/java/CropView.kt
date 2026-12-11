package io.github.johnrocky.litert.formulareader

import android.content.Context
import android.graphics.*
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.View
import kotlin.math.*

internal class CropView(context: Context) : View(context) {
  private val dp = resources.displayMetrics.density
  private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
  private val photoBounds = RectF()
  private val outline = RectF()
  private var bitmap: Bitmap? = null
  private var w = 1
  private var h = 1
  var box = Box(0, 0, 1, 1)
    private set

  private var focus: Box? = null
  private var zoomed = false
  private var scale = 1f
  private var ox = 0f
  private var oy = 0f
  private var downX = 0f
  private var downY = 0f
  private var original = box
  private var handle = -1
  var onChange: () -> Unit = {}

  private val gestures =
    GestureDetector(
      context,
      object : GestureDetector.SimpleOnGestureListener() {
        override fun onDoubleTap(e: MotionEvent): Boolean {
          zoomed = !zoomed
          focus = box
          handle = -1
          layoutPhoto()
          return true
        }
      },
    )

  fun clear() {
    bitmap = null
    invalidate()
  }

  fun show(photo: Bitmap, image: Raster, initial: Box, zoom: Boolean) {
    bitmap = photo
    w = image.width
    h = image.height
    box = initial
    focus = initial
    zoomed = zoom
    layoutPhoto()
  }

  private fun layoutPhoto() {
    val target = if (zoomed) focus ?: box else Box(0, 0, w, h)
    val padding = if (zoomed) 1.38f else 1.04f
    if (width <= 0 || height <= 0) return
    scale = min(width / (target.width * padding), height / (target.height * padding))
    fun offset(view: Int, size: Int, mid: Float): Float {
      val span = size * scale
      return if (span <= view) (view - span) / 2
      else (view / 2 - mid * scale).coerceIn(view - span, 0f)
    }
    ox = offset(width, w, (target.left + target.right) / 2f)
    oy = offset(height, h, (target.top + target.bottom) / 2f)
    invalidate()
  }

  override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) = layoutPhoto()

  private fun rect(): RectF {
    outline.set(
      ox + box.left * scale,
      oy + box.top * scale,
      ox + box.right * scale,
      oy + box.bottom * scale,
    )
    return outline
  }

  override fun onDraw(canvas: Canvas) {
    canvas.drawColor(0xffe9e7df.toInt())
    val photo = bitmap ?: return
    paint.color = Color.WHITE
    paint.style = Paint.Style.FILL
    photoBounds.set(ox, oy, ox + w * scale, oy + h * scale)
    canvas.drawBitmap(photo, null, photoBounds, paint)
    val r = rect()
    canvas.save()
    canvas.clipOutRect(r)
    canvas.drawColor(0x45172525)
    canvas.restore()
    paint.style = Paint.Style.STROKE
    paint.strokeWidth = 2 * dp
    paint.color = 0xff08766d.toInt()
    canvas.drawRect(r, paint)
    for (x in listOf(r.left, r.right)) for (y in listOf(r.top, r.bottom)) {
      paint.style = Paint.Style.FILL
      paint.color = Color.WHITE
      canvas.drawCircle(x, y, 5 * dp, paint)
      paint.style = Paint.Style.STROKE
      paint.color = 0xff08766d.toInt()
      canvas.drawCircle(x, y, 5 * dp, paint)
    }
    paint.style = Paint.Style.FILL
  }

  override fun onTouchEvent(event: MotionEvent): Boolean {
    if (!isEnabled || bitmap == null) return false
    if (gestures.onTouchEvent(event) && event.actionMasked == MotionEvent.ACTION_DOWN) return true
    when (event.actionMasked) {
      MotionEvent.ACTION_DOWN -> {
        val r = rect()
        val x = event.x
        val y = event.y
        val right = abs(x - r.right) < abs(x - r.left)
        val bottom = abs(y - r.bottom) < abs(y - r.top)
        val near =
          hypot(x - (if (right) r.right else r.left), y - (if (bottom) r.bottom else r.top)) <=
            28 * dp
        handle =
          if (near) (if (right) 1 else 0) + (if (bottom) 2 else 0)
          else if (r.contains(x, y)) 4 else -1
        original = box
        downX = x
        downY = y
        parent.requestDisallowInterceptTouchEvent(handle >= 0)
      }
      MotionEvent.ACTION_MOVE -> {
        if (handle < 0) return true
        val dx = ((event.x - downX) / scale).roundToInt()
        val dy = ((event.y - downY) / scale).roundToInt()
        val a = original
        val next =
          if (handle == 4) {
            val x = dx.coerceIn(-a.left, w - a.right)
            val y = dy.coerceIn(-a.top, h - a.bottom)
            Box(a.left + x, a.top + y, a.right + x, a.bottom + y)
          } else {
            val right = handle and 1 != 0
            val bottom = handle and 2 != 0
            Box(
              if (right) a.left else (a.left + dx).coerceIn(0, a.right - 1),
              if (bottom) a.top else (a.top + dy).coerceIn(0, a.bottom - 1),
              if (right) (a.right + dx).coerceIn(a.left + 1, w) else a.right,
              if (bottom) (a.bottom + dy).coerceIn(a.top + 1, h) else a.bottom,
            )
          }
        if (box != next) {
          box = next
          invalidate()
          onChange()
        }
      }
      MotionEvent.ACTION_UP,
      MotionEvent.ACTION_CANCEL -> {
        parent.requestDisallowInterceptTouchEvent(false)
        if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
        handle = -1
      }
    }
    return true
  }

  override fun performClick(): Boolean {
    super.performClick()
    return true
  }
}
