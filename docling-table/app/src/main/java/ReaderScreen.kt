package io.github.johnrocky.litert.tablereader

import android.annotation.SuppressLint
import android.app.Activity
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.*

@SuppressLint("SetTextI18n")
internal class ReaderScreen(private val activity: Activity) {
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

  val photo = CropView(activity)
  val pick = button("Pick photo")
  val take = button("Take photo")
  val read = button("Read table")
  val copy = button("Copy table")
  val state = text(12, grey)
  val backend = text(12, grey)
  private val code = text(12)
  private val toggle = button("Show DocLang")
  private val rawBox = ScrollView(activity)
  private val grid = TableLayout(activity).apply { isStretchAllColumns = true }
  private val fallback = text(15)
  private val noTable = text(14, grey)
  var document = DocLang()
    private set
  val examples = mutableListOf<View>()
  var selectExample: (Example) -> Unit = {}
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
            text = "Table Reader"
            typeface = Typeface.SERIF
          }
        )
        addView(pick)
        addView(take)
      }
    )
    root.addView(
      row().apply {
        for (example in TableReader.examples) {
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
      "Table crop. Drag a corner to resize or drag inside to move. Double tap to change zoom."
    photo.minimumHeight = dp(212)
    root.addView(photo, LinearLayout.LayoutParams(-1, dp(236)))
    root.addView(
      row().apply {
        grow(text(12, grey).apply { text = "Drag corners to frame the table" })
        addView(backend)
      }
    )
    read.background = background(teal)
    read.setTextColor(Color.WHITE)
    root.addView(read, LinearLayout.LayoutParams(-1, dp(44)).apply { topMargin = dp(5) })
    root.addView(state, -1, dp(24))
    val gridScroll = HorizontalScrollView(activity).apply {
      isFillViewport = true
      addView(grid)
    }
    root.addView(gridScroll, -1, -2)
    noTable.text = "No table found in this picture"
    root.addView(noTable)
    fallback.setTextIsSelectable(true)
    root.addView(fallback)
    root.addView(row().apply {
      grow(copy)
      grow(toggle)
    })
    code.typeface = Typeface.MONOSPACE
    code.setTextIsSelectable(true)
    code.setPadding(dp(8), dp(5), dp(8), dp(5))
    rawBox.background = background(0xfff1f4f1.toInt())
    rawBox.addView(code)
    root.addView(rawBox, -1, dp(68))
    toggle.setOnClickListener {
      val open = rawBox.visibility != View.VISIBLE
      rawBox.visibility = if (open) View.VISIBLE else View.GONE
      toggle.text = if (open) "Hide DocLang" else "Show DocLang"
    }
    clear()
  }

  fun clear() {
    document = DocLang()
    code.text = ""
    grid.removeAllViews()
    noTable.visibility = View.GONE
    fallback.visibility = View.GONE
    fallback.text = ""
    rawBox.visibility = View.GONE
    toggle.text = "Show DocLang"
    toggle.isEnabled = false
    copy.isEnabled = false
  }

  fun appendToken(token: String) {
    code.append(token)
    toggle.isEnabled = true
    if (document.append(token)) updateGrid()
  }

  fun finishRead() {
    document.finish()
    updateGrid()
    copy.isEnabled = document.rows.any { it.isNotEmpty() }
    if (!document.tableFound) {
      noTable.visibility = View.VISIBLE
      fallback.text = document.textContent
      fallback.visibility = View.VISIBLE
    }
  }

  private fun updateGrid() {
    for ((i, cells) in document.rows.withIndex()) {
      val row = grid.getChildAt(i) as? TableRow ?: TableRow(activity).also { grid.addView(it) }
      for (j in row.childCount until cells.size) {
        val cell = cells[j]
        row.addView(text(15).apply {
          text = cell.text
          gravity = Gravity.CENTER_VERTICAL
          setPadding(dp(8), dp(5), dp(8), dp(5))
          if (cell.header) typeface = Typeface.DEFAULT_BOLD
          background = GradientDrawable().apply {
            setColor(if (cell.header) 0xffe3efeb.toInt() else Color.WHITE)
            setStroke(dp(1), 0xffc6d7d0.toInt())
          }
        })
      }
    }
  }

  fun showReadFailure() { state.text = "Read failed" }
}
