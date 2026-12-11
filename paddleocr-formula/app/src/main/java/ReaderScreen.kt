package io.github.johnrocky.litert.formulareader

import android.annotation.SuppressLint
import android.app.Activity
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.SpannableString
import android.text.Spanned
import android.text.TextUtils
import android.text.method.LinkMovementMethod
import android.text.style.URLSpan
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.*
import java.util.Locale
import org.json.JSONObject

@SuppressLint("SetTextI18n", "SetJavaScriptEnabled")
internal class ReaderScreen(private val activity: Activity, onPage: () -> Unit) {
  private val ink = 0xff152923.toInt()
  private val grey = 0xff53635e.toInt()
  private val teal = 0xff185c52.toInt()
  private val root =
    LinearLayout(activity).apply {
      orientation = LinearLayout.VERTICAL
      setBackgroundColor(Color.WHITE)
    }

  private fun dp(v: Int) = (activity.resources.displayMetrics.density * v + .5f).toInt()

  private fun text(size: Int, color: Int = ink) =
    TextView(activity).apply {
      textSize = size.toFloat()
      setTextColor(color)
      includeFontPadding = false
    }

  private fun background(color: Int, radius: Int = 8) =
    GradientDrawable().apply {
      setColor(color)
      cornerRadius = dp(radius).toFloat()
    }

  private fun button(label: String) =
    Button(activity, null, android.R.attr.borderlessButtonStyle).apply {
      text = label
      isAllCaps = false
      textSize = 14f
      setTextColor(teal)
      minWidth = 0
      minimumWidth = 0
      minHeight = 0
      minimumHeight = 0
      setPadding(dp(8), 0, dp(8), 0)
    }

  private fun row() = LinearLayout(activity).apply { gravity = Gravity.CENTER_VERTICAL }

  private fun LinearLayout.grow(v: View) = addView(v, LinearLayout.LayoutParams(0, -2, 1f))

  private val credit =
    text(9, grey).apply {
      typeface = Typeface.create("sans-serif-condensed", Typeface.NORMAL)
      setPadding(0, dp(2), 0, dp(4))
      movementMethod = LinkMovementMethod.getInstance()
      setLinkTextColor(teal)
      visibility = View.GONE
    }
  val photo = CropView(activity)
  val pick = button("Pick photo")
  val take = button("Take photo")
  val read = button("Read formula")
  val copy = button("Copy LaTeX")
  val state = text(12, grey)
  val backend = text(12, grey)
  val stream = text(12, grey).apply { visibility = View.GONE }
  val code = text(12)
  val timing = text(12, grey)
  val examples = mutableListOf<View>()
  var selectExample: (Example) -> Unit = {}
  private val web = WebView(activity)
  private val fallback = text(15)
  private val problem = text(13)
  private val page = "file:///android_asset/formula.html"

  init {
    val scroll =
      ScrollView(activity).apply {
        isFillViewport = true
        addView(root)
      }
    activity.setContentView(scroll)
    scroll.setOnApplyWindowInsetsListener { view, insets ->
      val bars =
        insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
      view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
      insets
    }
    root.setPadding(dp(12), dp(4), dp(12), dp(4))
    root.addView(
      row().apply {
        grow(
          text(24).apply {
            text = "Formula Reader"
            typeface = Typeface.SERIF
          }
        )
        addView(pick)
        addView(take)
      }
    )
    root.addView(
      row().apply {
        for (example in Formula.examples) {
          val thumb =
            ImageView(activity).apply {
              val opts = BitmapFactory.Options().apply { inSampleSize = 8 }
              setImageBitmap(
                activity.assets.open("examples/" + example.file).use {
                  BitmapFactory.decodeStream(it, null, opts)
                }
              )
              scaleType = ImageView.ScaleType.CENTER_CROP
            }
          val card =
            row().apply {
              setPadding(dp(3), dp(3), dp(3), dp(3))
              addView(thumb, dp(32), dp(34))
              grow(
                text(12).apply {
                  text = example.label
                  setPadding(dp(5), 0, 0, 0)
                }
              )
              contentDescription = example.label
              isFocusable = true
              setOnClickListener { selectExample(example) }
            }
          examples.add(card)
          grow(card)
        }
      }
    )
    photo.contentDescription =
      "Formula crop. Drag a corner to resize or drag inside to move. Double tap to change zoom."
    photo.minimumHeight = dp(148)
    root.addView(photo, LinearLayout.LayoutParams(-1, dp(148), 1.15f))
    root.addView(credit)
    root.addView(
      row().apply {
        grow(text(12, grey).apply { text = "Drag corners to frame the formula" })
        addView(backend)
      }
    )
    read.background = background(teal)
    read.setTextColor(Color.WHITE)
    root.addView(read, LinearLayout.LayoutParams(-1, dp(44)).apply { topMargin = dp(5) })
    root.addView(
      row().apply {
        addView(state)
        stream.typeface = Typeface.MONOSPACE
        stream.isSingleLine = true
        stream.ellipsize = TextUtils.TruncateAt.START
        stream.setPadding(dp(7), 0, 0, 0)
        grow(stream)
      },
      -1,
      dp(22),
    )
    web.settings.apply {
      javaScriptEnabled = true
      blockNetworkLoads = true
      allowContentAccess = false
      builtInZoomControls = true
      displayZoomControls = false
    }
    web.webViewClient =
      object : WebViewClient() {
        override fun onPageFinished(view: WebView, url: String) {
          if (url == page) onPage()
        }
      }
    web.setBackgroundColor(Color.WHITE)
    val drawing =
      FrameLayout(activity).apply {
        addView(web, -1, -1)
        addView(
          ScrollView(activity).apply {
            addView(fallback)
            visibility = View.GONE
          },
          -1,
          -1,
        )
      }
    root.addView(drawing, LinearLayout.LayoutParams(-1, dp(76), 1f))
    fallback.typeface = Typeface.MONOSPACE
    problem.text = "Could not draw this LaTeX"
    problem.visibility = View.GONE
    root.addView(problem)
    code.typeface = Typeface.MONOSPACE
    code.setTextIsSelectable(true)
    code.hint = "LaTeX will appear here"
    code.setPadding(dp(8), dp(5), dp(8), dp(5))
    root.addView(
      ScrollView(activity).apply {
        background = background(0xfff1f4f1.toInt())
        addView(code)
      },
      -1,
      dp(44),
    )
    root.addView(
      row().apply {
        gravity = Gravity.END or Gravity.CENTER_VERTICAL
        grow(timing)
        addView(copy)
      }
    )
    copy.isEnabled = false
    web.loadUrl(page)
  }

  fun showCredit(source: Credit?) {
    credit.text =
      source?.let {
        SpannableString(it.text).apply {
          for ((label, url) in it.links) {
            val start = it.text.indexOf(label)
            setSpan(URLSpan(url), start, start + label.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
          }
        }
      }
    credit.visibility = if (source == null) View.GONE else View.VISIBLE
  }

  fun showReadTime(totalMs: Long) {
    val label = readTimeLabel(totalMs, activity.intent.getBooleanExtra("show_time", true))
    timing.text = label
    timing.visibility = if (label == null) View.GONE else View.VISIBLE
  }

  fun appendToken(token: String) {
    stream.append(token)
    stream.visibility = View.VISIBLE
  }

  private fun clearStream() {
    stream.text = ""
    stream.visibility = View.GONE
  }

  fun showReadFailure() {
    clearStream()
    state.text = "Read failed"
  }

  fun clear() {
    code.text = ""
    timing.text = ""
    timing.visibility = View.GONE
    clearStream()
    copy.isEnabled = false
    problem.visibility = View.GONE
    (fallback.parent as View).visibility = View.GONE
    web.visibility = View.VISIBLE
    web.evaluateJavascript("window.clearFormula && clearFormula()", null)
  }

  fun showRaw(raw: String) {
    web.visibility = View.GONE
    fallback.text = raw
    (fallback.parent as View).visibility = View.VISIBLE
    problem.visibility = View.VISIBLE
  }

  fun render(raw: String, complete: (Boolean) -> Unit) {
    clearStream()
    code.text = raw
    (code.parent as ScrollView).scrollTo(0, 0)
    copy.isEnabled = raw.isNotEmpty()
    val js =
      "renderFormula(" + JSONObject.quote(Formula.clean(raw)) + "," + JSONObject.quote(raw) + ")"
    web.evaluateJavascript(js) { value ->
      val ok = value == "true"
      if (!ok) showRaw(raw)
      complete(ok)
    }
  }
}

internal fun readTimeLabel(totalMs: Long, showTime: Boolean): String? =
  if (showTime)
    String.format(Locale.US, "Read in %.2f s · on this phone · offline", totalMs / 1000.0)
  else null
