package com.johnrocky.photosearch

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.*
import androidx.recyclerview.widget.DefaultItemAnimator
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.RecyclerView

fun Context.dp(n: Int) = (resources.displayMetrics.density * n + 0.5f).toInt()

fun rounded(color: Int, radius: Float = 0f) =
    GradientDrawable().apply {
        setColor(color)
        cornerRadius = radius
    }

internal class TileAnimator : DefaultItemAnimator() {
    init {
        supportsChangeAnimations = false
        moveDuration = 600
    }

    // RecyclerView can classify a photo entering the viewport as an addition on a reorder.
    // Show it immediately while existing holders move to their new positions.
    override fun animateAdd(holder: RecyclerView.ViewHolder): Boolean {
        endAnimation(holder)
        holder.itemView.alpha = 1f
        dispatchAddFinished(holder)
        return false
    }
}

private data class Tile(
    val photo: Photo,
    val span: Int,
    val cosine: Double?,
    val elapsedMs: Double? = null,
)

class Tiles(private val context: Context) : RecyclerView.Adapter<Tiles.Holder>() {
    class Holder(
        val column: LinearLayout,
        val tile: FrameLayout,
        val photo: ImageView,
        val label: TextView,
        val footer: TextView,
    ) : RecyclerView.ViewHolder(column)

    private var items = emptyList<Tile>()
    private var thumbnails = emptyMap<String, Bitmap>()
    private var enteringHero: String? = null
    private var nextId = 0L
    private val rowIds = mutableMapOf<String, Long>()

    init {
        setHasStableIds(true)
    }

    override fun getItemId(position: Int) = rowIds.getValue(items[position].photo.id)

    override fun getItemCount() = items.size

    fun span(position: Int) = items[position].span

    fun show(photos: List<Photo>, loaded: Map<String, Bitmap>, result: Result?) {
        thumbnails = loaded
        val available = photos.filter { it.hash in loaded }
        val byId = available.associateBy { it.id }
        val matched =
            result?.hits.orEmpty().mapIndexedNotNull { i, hit ->
                byId[hit.id]?.let {
                    Tile(
                        it,
                        when (i) {
                            0 -> 6
                            1,
                            2 -> 3
                            else -> 2
                        },
                        hit.cosine.takeIf { i < 3 },
                        result?.totalMs?.takeIf { i == 0 },
                    )
                }
            }
        val shown = matched.mapTo(HashSet()) { it.photo.id }
        val next = matched + available.filter { it.id !in shown }.map { Tile(it, 2, null) }
        if (items == next) return
        val nextHero = next.firstOrNull()?.takeIf { it.span == 6 }?.photo?.id
        if (nextHero != items.firstOrNull()?.takeIf { it.span == 6 }?.photo?.id)
            enteringHero = nextHero
        val old = items
        val diff =
            DiffUtil.calculateDiff(
                object : DiffUtil.Callback() {
                    override fun getOldListSize() = old.size

                    override fun getNewListSize() = next.size

                    override fun areItemsTheSame(o: Int, n: Int) =
                        old[o].photo.id == next[n].photo.id

                    override fun areContentsTheSame(o: Int, n: Int) = old[o] == next[n]
                }
            )
        items = next
        for (item in next) rowIds.getOrPut(item.photo.id) { nextId++ }
        diff.dispatchUpdatesTo(this)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
        val frame = FrameLayout(context)
        val image = ImageView(context).apply { scaleType = ImageView.ScaleType.CENTER_CROP }
        frame.addView(image, FrameLayout.LayoutParams(-1, -1))
        val label =
            TextView(context).apply {
                textSize = 15f
                setTextColor(Color.WHITE)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setPadding(context.dp(8), context.dp(4), context.dp(8), context.dp(4))
                background = rounded(0xd91c2023.toInt(), context.dp(12).toFloat())
            }
        frame.addView(
            label,
            FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.END).apply {
                rightMargin = context.dp(8)
                bottomMargin = context.dp(8)
            },
        )
        val column = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        column.addView(frame)
        val footer =
            TextView(context).apply {
                textSize = 18f
                setTextColor(Color.WHITE)
                setTypeface(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(context.dp(12), context.dp(5), context.dp(8), context.dp(5))
            }
        column.addView(footer)
        return Holder(column, frame, image, label, footer)
    }

    override fun onBindViewHolder(h: Holder, pos: Int) {
        val t = items[pos]
        val w =
            ((h.column.parent as? View)?.width?.takeIf { it > 0 }
                ?: context.resources.displayMetrics.widthPixels) * t.span / 6
        h.tile.layoutParams =
            LinearLayout.LayoutParams(-1, if (t.span == 6) (w * .67).toInt() else w)
        val gap = context.dp(if (t.span == 6) 3 else 1)
        h.tile.setPadding(gap, gap, gap, gap)
        val hero = t.span == 6
        h.photo.animate().cancel()
        val grow = hero && enteringHero == t.photo.id
        h.photo.scaleX = if (grow) 0.55f else 1f
        h.photo.scaleY = if (grow) 0.55f else 1f
        if (grow) {
            enteringHero = null
            h.photo.animate().scaleX(1f).scaleY(1f).setDuration(600).start()
        }
        h.tile.elevation = if (hero) context.dp(8).toFloat() else 0f
        h.tile.outlineSpotShadowColor = 0xffb8ffe4.toInt()
        h.tile.background =
            rounded(
                if (hero) 0xff8da99e.toInt() else 0xff101314.toInt(),
                if (hero) context.dp(3).toFloat() else 0f,
            )
        h.label.visibility = if (t.cosine != null) View.VISIBLE else View.GONE
        h.label.text = t.cosine?.let(::similarityLabel)
        h.footer.visibility = if (hero) View.VISIBLE else View.GONE
        h.footer.text = t.elapsedMs?.let(::timeLabel)
        h.photo.contentDescription =
            if (t.photo.page.isEmpty()) "Added photo" else "Sample photo ${t.photo.id}"
        h.photo.setImageBitmap(thumbnails.getValue(t.photo.hash))
    }
}
