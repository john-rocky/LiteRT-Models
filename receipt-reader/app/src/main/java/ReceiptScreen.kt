package io.github.johnrocky.litert.ovisreceipt

import android.animation.ValueAnimator
import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.animation.LinearInterpolator
import android.view.animation.OvershootInterpolator
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import kotlin.math.roundToInt

internal class ReceiptScreen(private val activity: Activity) {
  private val screenBg = Color.rgb(14, 20, 18)
  private val card = Color.rgb(25, 34, 30)
  private val ink = Color.rgb(240, 245, 242)
  private val grey = Color.rgb(139, 156, 149)
  private val faint = Color.rgb(74, 89, 83)
  private val accent = Color.rgb(46, 214, 140)

  private fun dp(size: Int) = (size * activity.resources.displayMetrics.density).roundToInt()

  private fun rounded(color: Int, radius: Int, stroke: Int? = null) =
    GradientDrawable().apply {
      setColor(color)
      cornerRadius = dp(radius).toFloat()
      if (stroke != null) setStroke(dp(1), stroke)
    }

  private fun column() = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }

  private fun row() = LinearLayout(activity).apply { gravity = Gravity.CENTER_VERTICAL }

  private fun text(size: Int, color: Int = ink) =
    TextView(activity).apply {
      textSize = size.toFloat()
      setTextColor(color)
    }

  private fun button(label: String) =
    Button(activity, null, android.R.attr.borderlessButtonStyle).apply {
      text = label
      isAllCaps = false
      textSize = 14f
      setTextColor(grey)
      minWidth = 0
      minimumWidth = 0
      minHeight = dp(36)
      minimumHeight = dp(36)
      setPadding(dp(6), 0, dp(6), 0)
    }

  private fun share() = LinearLayout.LayoutParams(0, -2, 1f)

  private val root = column()
  val status = text(13, grey)
  val photo =
    ImageView(activity).apply {
      scaleType = ImageView.ScaleType.FIT_CENTER
      contentDescription = "Selected receipt or page"
    }
  private val scanLine =
    View(activity).apply {
      background =
        GradientDrawable(
          GradientDrawable.Orientation.TOP_BOTTOM,
          intArrayOf(Color.TRANSPARENT, Color.argb(150, 46, 214, 140), Color.TRANSPARENT),
        )
      visibility = View.INVISIBLE
    }
  private val photoFrame =
    FrameLayout(activity).apply {
      background = rounded(Color.rgb(30, 40, 36), 18)
      clipToOutline = true
      addView(photo, FrameLayout.LayoutParams(-1, -1))
      addView(scanLine, FrameLayout.LayoutParams(-1, dp(56)))
    }
  private var scanAnimator: ValueAnimator? = null
  val pick = button("Pick photo")
  val take = button("Take photo")
  val examples = button("Examples")
  val fieldsMode = button("Fields")
  val textMode = button("Full text")
  val read =
    Button(activity, null, android.R.attr.borderlessButtonStyle).apply {
      text = "Read receipt"
      isAllCaps = false
      textSize = 17f
      typeface = Typeface.DEFAULT_BOLD
      background =
        android.graphics.drawable.StateListDrawable().apply {
          addState(intArrayOf(android.R.attr.state_pressed), rounded(Color.rgb(160, 245, 205), 26))
          addState(intArrayOf(), rounded(accent, 26))
        }
      setTextColor(background.let { Color.rgb(8, 30, 20) })
      minHeight = dp(52)
      minimumHeight = dp(52)
    }
  private val cardTitle =
    text(12, grey).apply {
      typeface = Typeface.DEFAULT_BOLD
      letterSpacing = 0.12f
    }
  private val fields = column()
  private val fieldCard =
    column().apply {
      background = rounded(card, 18)
      setPadding(dp(14), dp(10), dp(14), dp(10))
      addView(cardTitle)
      addView(fields)
    }
  private val fieldValues = mutableMapOf<String, TextView>()
  private var filled = 0
  private val raw =
    text(12, faint).apply {
      maxLines = 1
      ellipsize = android.text.TextUtils.TruncateAt.START
      typeface = Typeface.MONOSPACE
    }
  // Shows the newest end of the streamed answer on one line.
  private val rawLine = raw
  val markdown =
    text(14).apply {
      typeface = Typeface.MONOSPACE
      setTextIsSelectable(true)
      setPadding(dp(12), dp(8), dp(12), dp(8))
    }
  val document =
    ScrollView(activity).apply {
      background = rounded(card, 18)
      addView(markdown)
      isFillViewport = true
    }
  val pill = text(11, accent).apply { visibility = View.INVISIBLE }
  val timing = text(15, accent).apply { typeface = Typeface.DEFAULT_BOLD }

  init {
    val outer =
      ScrollView(activity).apply {
        isFillViewport = true
        setBackgroundColor(screenBg)
        setOnApplyWindowInsetsListener { view, insets ->
          val bars =
            insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
          view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
          WindowInsets.CONSUMED
        }
      }
    activity.window.statusBarColor = screenBg
    activity.window.navigationBarColor = screenBg
    root.setPadding(dp(14), dp(4), dp(14), dp(10))
    root.addView(
      row().apply {
        setPadding(dp(2), dp(6), dp(2), dp(2))
        addView(
          text(19).apply {
            text = "Receipt Reader"
            typeface = Typeface.DEFAULT_BOLD
          },
          share(),
        )
        addView(
          pill.apply {
            text = "ON-DEVICE · NO NETWORK"
            typeface = Typeface.DEFAULT_BOLD
            letterSpacing = 0.08f
            background = rounded(Color.TRANSPARENT, 12, accent)
            setPadding(dp(10), dp(4), dp(10), dp(4))
          }
        )
      }
    )
    root.addView(
      row().apply {
        addView(pick, share())
        addView(take, share())
        addView(examples, share())
      }
    )
    root.addView(photoFrame, LinearLayout.LayoutParams(-1, 0, 2f))
    photoFrame.minimumHeight = dp(160)
    root.addView(
      row().apply {
        setPadding(dp(2), dp(2), dp(2), 0)
        addView(status, share())
        addView(fieldsMode)
        addView(text(14, faint).apply { text = "/" })
        addView(textMode)
      }
    )
    root.addView(fieldCard)
    root.addView(
      rawLine,
      LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4) },
    )
    root.addView(document, LinearLayout.LayoutParams(-1, 0, 0.62f))
    root.addView(
      timing,
      LinearLayout.LayoutParams(-1, -2).apply {
        topMargin = dp(4)
        bottomMargin = dp(6)
      },
    )
    root.addView(read, LinearLayout.LayoutParams(-1, -2))
    val page = FrameLayout(activity)
    page.addView(root)
    outer.addView(page)
    outer.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
      val height = maxOf(dp(560), outer.height - outer.paddingTop - outer.paddingBottom)
      if (root.layoutParams.height != height) {
        root.layoutParams = root.layoutParams.apply { this.height = height }
      }
    }
    activity.setContentView(outer)
  }

  fun setMode(fullText: Boolean, keys: List<String>) {
    fieldCard.visibility = if (fullText) View.GONE else View.VISIBLE
    rawLine.visibility = fieldCard.visibility
    document.visibility = if (fullText) View.VISIBLE else View.GONE
    for ((button, on) in listOf(fieldsMode to !fullText, textMode to fullText)) {
      button.setTypeface(null, if (on) Typeface.BOLD else Typeface.NORMAL)
      button.setTextColor(if (on) ink else grey)
      button.isSelected = on
    }
    fields.removeAllViews()
    fieldValues.clear()
    for (pair in keys.chunked(2)) {
      val line = row()
      for (key in pair) {
        val label =
          when (key) {
            "store_name" -> "Store"
            else -> key.replace('_', ' ').replaceFirstChar { it.uppercase() }
          }
        val value =
          text(24).apply {
            maxLines = 2
            typeface = Typeface.DEFAULT_BOLD
            minHeight = dp(32)
            setPadding(dp(4), 0, dp(4), 0)
          }
        fieldValues[key] = value
        line.addView(
          column().apply {
            setPadding(0, dp(6), dp(4), dp(2))
            addView(
              text(12, grey).apply {
                text = label
                setPadding(dp(4), 0, 0, 0)
              }
            )
            addView(value)
          },
          share(),
        )
      }
      fields.addView(line)
    }
    clear()
  }

  fun appendRaw(chunk: String) {
    raw.append(chunk)
  }

  fun clear() {
    raw.text = ""
    markdown.text = ""
    timing.text = ""
    filled = 0
    cardTitle.text = "EXPENSE"
    cardTitle.setTextColor(grey)
    fieldValues.values.forEach {
      it.text = ""
      it.setTextColor(faint)
      it.background = null
    }
  }

  /** Sweeps a light band over the photo while the model reads it. */
  fun scanning(on: Boolean) {
    scanAnimator?.cancel()
    scanAnimator = null
    if (!on) {
      scanLine.visibility = View.INVISIBLE
      return
    }
    scanLine.visibility = View.VISIBLE
    scanAnimator =
      ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1800
        repeatCount = ValueAnimator.INFINITE
        repeatMode = ValueAnimator.REVERSE
        interpolator = LinearInterpolator()
        addUpdateListener {
          val travel = (photoFrame.height - scanLine.height).coerceAtLeast(0)
          scanLine.translationY = travel * (it.animatedValue as Float)
        }
        start()
      }
  }

  fun showField(key: String, value: String) {
    val view = fieldValues[key] ?: return
    view.text = value
    view.setTextColor(if (value == "-") faint else ink)
    view.background = rounded(Color.argb(90, 46, 214, 140), 8)
    view.scaleX = 1.18f
    view.scaleY = 1.18f
    view.pivotX = 0f
    view.animate().scaleX(1f).scaleY(1f).setDuration(320).setInterpolator(OvershootInterpolator()).start()
    view.postDelayed({ view.background = null }, 600)
    if (value != "-") filled++
    if (filled == fieldValues.size) {
      raw.text = ""
      cardTitle.text = "✓ EXPENSE FILLED · NO TYPING"
      cardTitle.setTextColor(accent)
    }
  }

  fun controls(enabled: Boolean, canRead: Boolean = enabled) {
    listOf(pick, take, examples, fieldsMode, textMode).forEach { it.isEnabled = enabled }
    read.isEnabled = canRead
    read.alpha = if (canRead) 1f else 0.45f
  }
}
