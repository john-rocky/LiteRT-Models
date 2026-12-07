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

internal class ResultCards(context: Context) : FrameLayout(context) {
  private val c = context
  private val rows = mutableMapOf<String, LinearLayout>()
  private val heightPerCard =
    c.dp((96 * resources.configuration.fontScale.coerceAtLeast(1f)).roundToInt())

  fun clear() {
    rows.clear()
    removeAllViews()
    minimumHeight = 0
  }

  fun show(hits: List<Hit>, answers: List<Answer>? = null) {
    val newRows =
      answers?.map { it.document to it.probability } ?: hits.map { it.document to it.cosine }
    val displayed = newRows.take(5)
    val oldRanks = hits.mapIndexed { rank, hit -> hit.document.id to rank }.toMap()
    minimumHeight = heightPerCard * displayed.size
    val final = answers != null
    if (!final) {
      clear()
      minimumHeight = heightPerCard * displayed.size
    }
    val newIds = displayed.map { it.first.id }.toSet()
    for (id in rows.keys.toList() - newIds) {
      val outgoing = rows.remove(id)!!
      outgoing
        .animate()
        .translationY(heightPerCard * displayed.size.toFloat())
        .alpha(0f)
        .setDuration(500)
        .withEndAction { removeView(outgoing) }
        .start()
    }
    for ((rank, item) in displayed.withIndex()) {
      val (note, score) = item
      val old = oldRanks.getValue(note.id)
      val best = final && rank == 0
      val card =
        rows.getOrPut(note.id) {
          LinearLayout(c).also {
            addView(it, LayoutParams(-1, heightPerCard - c.dp(7)))
            it.translationY = heightPerCard * (if (final) minOf(old, 5) else rank).toFloat()
          }
        }
      card.removeAllViews()
      card.gravity = Gravity.CENTER_VERTICAL
      card.setPadding(c.dp(12), c.dp(5), c.dp(12), c.dp(5))
      card.background =
        c.rounded(
          if (best) Color.rgb(32, 53, 43) else Color.rgb(32, 41, 38),
          13,
          if (best) mint else Color.rgb(51, 64, 58),
        )
      val body = LinearLayout(c).apply { orientation = LinearLayout.VERTICAL }
      card.addView(body, LinearLayout.LayoutParams(0, -2, 1f))
      if (best || final && old != rank) {
        val chips = LinearLayout(c)
        fun chip(value: String, highlighted: Boolean) {
          val view = c.label(value, 11, if (highlighted) night else ink, true)
          view.background = c.rounded(if (highlighted) mint else Color.rgb(64, 78, 70), 6)
          view.setPadding(c.dp(5), c.dp(1), c.dp(5), c.dp(1))
          chips.addView(view, LinearLayout.LayoutParams(-2, -2).apply { marginEnd = c.dp(5) })
        }
        if (best) chip("Best answer", true)
        if (old != rank) chip("${if (old > rank) "↑" else "↓"} from #${old + 1}", false)
        body.addView(chips)
      }
      body.addView(
        c.label(note.text, 16).apply {
          maxLines = 3
          ellipsize = TextUtils.TruncateAt.END
          contentDescription = note.text
        }
      )
      val metric =
        LinearLayout(c).apply {
          orientation = LinearLayout.VERTICAL
          gravity = Gravity.END
        }
      card.addView(metric, LinearLayout.LayoutParams(c.dp(65), -2).apply { marginStart = c.dp(8) })
      metric.addView(
        c.label(String.format(Locale.ROOT, "%.3f", score), 16, if (best) mint else ink, true)
      )
      val rail = FrameLayout(c).apply { background = c.rounded(Color.rgb(69, 83, 76), 2) }
      val bar = View(c).apply { background = c.rounded(if (final) mint else muted, 2) }
      rail.addView(bar, LayoutParams((c.dp(63) * score.coerceIn(0.0, 1.0)).roundToInt(), -1))
      metric.addView(
        rail,
        LinearLayout.LayoutParams(c.dp(63), c.dp(3)).apply {
          topMargin = c.dp(4)
          bottomMargin = c.dp(4)
        },
      )
      metric.addView(c.label(if (final) "relevance" else "similarity", 11, muted))
      if (final)
        card
          .animate()
          .translationY(heightPerCard * rank.toFloat())
          .translationZ(if (best) c.dp(5).toFloat() else 0f)
          .setDuration(500)
          .setInterpolator(DecelerateInterpolator())
          .start()
    }
  }
}
