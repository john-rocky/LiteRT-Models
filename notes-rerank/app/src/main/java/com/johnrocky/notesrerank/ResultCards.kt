package com.johnrocky.notesrerank

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale
import kotlin.math.roundToInt

internal fun Context.dp(n: Int) = (n * resources.displayMetrics.density).roundToInt()

internal val ink = Color.rgb(240, 246, 242)
internal val muted = Color.rgb(174, 190, 183)
private val amber = Color.rgb(246, 190, 91)
internal val mint = Color.rgb(145, 233, 181)
internal val night = Color.rgb(17, 23, 22)

internal fun Context.rounded(color: Int, radius: Int, stroke: Int? = null) =
  GradientDrawable().apply {
    setColor(color)
    cornerRadius = dp(radius).toFloat()
    if (stroke != null) setStroke(dp(1), stroke)
  }

internal fun Context.label(value: String, size: Int, color: Int = ink, bold: Boolean = false) =
  TextView(this).apply {
    text = value
    textSize = size.toFloat()
    setTextColor(color)
    if (bold) setTypeface(typeface, Typeface.BOLD)
    includeFontPadding = false
  }

internal class ResultCards(context: Context) : LinearLayout(context) {
  init {
    orientation = VERTICAL
  }

  fun clear() = removeAllViews()

  fun show(hits: List<Hit>, answers: List<Answer>? = null) {
    val displayed =
      answers?.filter { it.probability >= 0.01 }?.take(3)?.map { it.document to it.probability }
        ?: hits.take(3).map { it.document to it.cosine }
    val searchRanks = hits.mapIndexed { rank, hit -> hit.document.id to rank }.toMap()
    val searchTops = (0 until childCount).associate {
      val card = getChildAt(it)
      card.tag to card.top
    }
    val previousBottom = height
    clear()
    for ((rank, item) in displayed.withIndex()) {
      val (note, score) = item
      val old = searchRanks.getValue(note.id)
      val reranked = answers != null
      val best = reranked && rank == 0
      val card = LinearLayout(context).apply {
        tag = note.id
        orientation = VERTICAL
        setPadding(context.dp(12), context.dp(8), context.dp(12), context.dp(10))
        background = context.rounded(
          if (best) Color.rgb(32, 53, 43) else Color.rgb(32, 41, 38),
          13,
          when {
            best -> mint
            !reranked && old == 0 -> amber
            else -> Color.rgb(51, 64, 58)
          },
        )
      }
      addView(card, LayoutParams(-1, -2).apply { bottomMargin = context.dp(7) })
      val header = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
      card.addView(header)
      val chips = LinearLayout(context).apply { orientation = VERTICAL }
      header.addView(chips, LayoutParams(0, -2, 1f))
      if (best) chips.addChip("Best answer", mint, night)
      if (old == 0) chips.addChip("Search's pick", amber, night, if (reranked) 0.6f else 1f)
      if (reranked && old != rank) {
        chips.addChip("${if (old > rank) "↑" else "↓"} from #${old + 1}", Color.rgb(64, 78, 70), ink)
      }
      header.addView(metric(score, reranked, best))
      card.addView(context.label(note.text, 20).apply {
        maxLines = 3
        ellipsize = TextUtils.TruncateAt.END
        contentDescription = note.text
      }, LayoutParams(-1, -2).apply { topMargin = context.dp(4) })

      if (reranked) {
        val startTop = searchTops[note.id] ?: previousBottom
        // The cards wrap to their text. Slide from the actual search position after layout.
        card.addOnLayoutChangeListener(object : View.OnLayoutChangeListener {
          override fun onLayoutChange(v: View, l: Int, t: Int, r: Int, b: Int,
                                      oldL: Int, oldT: Int, oldR: Int, oldB: Int) {
            v.removeOnLayoutChangeListener(this)
            v.translationY = (startTop - t).toFloat()
            v.animate().translationY(0f).translationZ(if (best) context.dp(5).toFloat() else 0f)
              .setDuration(500).setInterpolator(DecelerateInterpolator()).start()
          }
        })
      }
    }
  }

  private fun LinearLayout.addChip(value: String, fill: Int, textColor: Int, opacity: Float = 1f) {
    val chip = context.label(value, 14, textColor, true).apply {
      background = context.rounded(fill, 6)
      setPadding(context.dp(5), context.dp(1), context.dp(5), context.dp(1))
      alpha = opacity
    }
    addView(chip, LayoutParams(-2, -2).apply { if (childCount > 0) topMargin = context.dp(2) })
  }

  private fun metric(score: Double, reranked: Boolean, best: Boolean) = LinearLayout(context).apply {
    orientation = VERTICAL
    gravity = Gravity.END
    addView(context.label(String.format(Locale.ROOT, "%.3f", score), 22, if (best) mint else ink, true))
    val rail = FrameLayout(context).apply { background = context.rounded(Color.rgb(69, 83, 76), 2) }
    val bar = View(context).apply { background = context.rounded(if (reranked) mint else muted, 2) }
    val railWidth = context.dp(63)
    rail.addView(bar, FrameLayout.LayoutParams((railWidth * score.coerceIn(0.0, 1.0)).roundToInt(), -1))
    addView(rail, LayoutParams(railWidth, context.dp(3)).apply {
      topMargin = context.dp(2)
      bottomMargin = context.dp(2)
    })
    addView(context.label(if (reranked) "relevance" else "similarity", 14, muted))
  }
}
