package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.roundToInt

class MainActivity : Activity() {
  private val owner = Any()
  private var destroyed = false
  private var busy = false
  private var prepared: PhotoImport.PreparedImage? = null
  private var document: SvgDocument? = null
  private var renderFailure = false
  private lateinit var choose: Button
  private lateinit var redraw: Button
  private lateinit var share: Button
  private lateinit var reset: Button
  private lateinit var status: TextView
  private lateinit var photo: ImageView
  private lateinit var artwork: SvgCanvas
  private lateinit var swatches: List<Button>

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    buildScreen()
    if (modelFiles().find() == null) {
      status.text = ModelFiles.MISSING_MESSAGE
    }
  }

  private fun modelFiles() = ModelFiles(getExternalFilesDir(null), filesDir)

  private fun pickImage() {
    try {
      @Suppress("DEPRECATION")
      startActivityForResult(Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*"), PICK_IMAGE)
    } catch (failure: Exception) {
      showError("The photo picker could not be opened.", failure)
    }
  }

  @Deprecated("Activity result API")
  override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
    super.onActivityResult(requestCode, resultCode, data)
    if (requestCode != PICK_IMAGE || resultCode != RESULT_OK) return
    val uri = data?.data ?: return
    busy = true
    document = null
    artwork.clear()
    prepared = null
    photo.setImageDrawable(null)
    status.text = "Preparing image…"
    updateControls()
    ModelHost.worker.execute {
      try {
        val image = PhotoImport.prepare(contentResolver, uri)
        onScreen {
          prepared = image
          photo.setImageBitmap(image.preview)
          busy = false
          status.text = if (modelFiles().find() != null) {
            "Ready to redraw."
          } else {
            ModelFiles.MISSING_MESSAGE
          }
          updateControls()
        }
      } catch (failure: Throwable) {
        onScreen {
          busy = false
          showError("Could not prepare image.", failure)
          updateControls()
        }
      }
    }
  }

  private fun redrawImage() {
    val image = prepared ?: return
    val tappedAt = SystemClock.elapsedRealtimeNanos()
    busy = true
    document = null
    renderFailure = false
    artwork.clear()
    status.text = "Checking model file…"
    updateControls()
    ModelHost.worker.execute {
      try {
        val result = ModelHost.redraw(
          owner, modelFiles(), cacheDir, image.png, tappedAt,
          onVerified = { onScreen { status.text = "Starting model…" } },
          onSnapshot = { snapshot ->
            onScreen {
              if (!renderFailure) {
                try {
                  artwork.show(snapshot)
                  status.text = "Redrawing…"
                } catch (failure: Throwable) {
                  renderFailure = true
                  showError("Could not draw the SVG.", failure)
                }
              }
            }
          },
        )
        onScreen {
          busy = false
          if (!renderFailure) {
            try {
              artwork.show(result.snapshot)
              document = result
              artwork.enableEditing(true)
              status.text = "Tap a shape to select its part. Recolor or drag to move it."
            } catch (failure: Throwable) {
              showError("Could not draw the SVG.", failure)
            }
          }
          updateControls()
        }
      } catch (failure: Throwable) {
        onScreen {
          busy = false
          showError("Redraw failed.", failure)
          updateControls()
        }
      }
    }
  }

  private fun onScreen(action: () -> Unit) {
    runOnUiThread { if (!destroyed && !isFinishing) action() }
  }

  private fun showError(message: String, failure: Throwable) {
    Log.e(ModelHost.TAG, message, failure)
    status.text = listOfNotNull(message, failure.message).joinToString(" ")
  }

  private fun shareSvg() {
    val result = document ?: return
    val send = Intent(Intent.ACTION_SEND).apply {
      type = "text/plain"
      putExtra(Intent.EXTRA_SUBJECT, "Vector Redraw")
      putExtra(Intent.EXTRA_TEXT, artwork.editedSvg(result))
    }
    try {
      startActivity(Intent.createChooser(send, "Share SVG"))
    } catch (failure: Exception) {
      showError("Could not share the SVG.", failure)
    }
  }

  private fun updateControls() {
    choose.isEnabled = !busy
    redraw.isEnabled = !busy && prepared != null
    share.isEnabled = !busy && document != null
    reset.isEnabled = share.isEnabled
    if (!share.isEnabled) swatches.forEach { it.isEnabled = false }
  }

  override fun onDestroy() {
    destroyed = true
    ModelHost.release(owner)
    super.onDestroy()
  }

  private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
    setColor(color)
    cornerRadius = dp(radius).toFloat()
  }

  private fun button(label: String, action: () -> Unit) = Button(this).apply {
    text = label
    isAllCaps = false
    setOnClickListener { action() }
  }

  private fun label(text: String) = TextView(this).apply {
    this.text = text
    textSize = 13f
    setTextColor(Color.rgb(78, 87, 96))
  }

  private fun buildScreen() {
    val content = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      setBackgroundColor(Color.rgb(242, 244, 247))
      setPadding(dp(16), dp(12), dp(16), dp(12))
      setOnApplyWindowInsetsListener { view, insets ->
        val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
        view.setPadding(bars.left + dp(16), bars.top + dp(12), bars.right + dp(16), bars.bottom + dp(12))
        WindowInsets.CONSUMED
      }
    }
    content.addView(TextView(this).apply {
      text = "Vector Redraw"
      textSize = 23f
      typeface = Typeface.DEFAULT_BOLD
      setTextColor(Color.rgb(26, 36, 45))
    })
    choose = button("Choose image", ::pickImage)
    content.addView(choose, LinearLayout.LayoutParams(-1, -2))
    photo = ImageView(this).apply {
      scaleType = ImageView.ScaleType.FIT_CENTER
      contentDescription = "Selected image"
      background = rounded(Color.WHITE, 8)
    }
    content.addView(photo, LinearLayout.LayoutParams(-1, 0, 1f))
    redraw = button("Redraw as SVG", ::redrawImage).apply {
      setTextColor(Color.WHITE)
      background = rounded(Color.rgb(24, 87, 144), 12)
      minHeight = dp(48)
    }
    content.addView(redraw, LinearLayout.LayoutParams(-1, -2).apply {
      topMargin = dp(6)
    })
    status = label("Choose an image.").apply {
      accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
      setPadding(0, dp(4), 0, dp(4))
    }
    content.addView(status, LinearLayout.LayoutParams(-1, -2))
    content.addView(label("SVG"))
    artwork = SvgCanvas(this).apply {
      contentDescription = "SVG canvas. Tap a shape to select its part, then drag to move it."
    }
    content.addView(artwork, LinearLayout.LayoutParams(-1, 0, 1f))
    val palette = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
    val colors = listOf(
      "Black" to "#20252B", "White" to "#FFFFFF", "Red" to "#D83D45",
      "Yellow" to "#F3BD32", "Green" to "#289763", "Blue" to "#2875D8", "Purple" to "#8D58CB",
    )
    swatches = colors.map { (name, color) ->
      Button(this).apply {
        contentDescription = "$name color"
        minWidth = 0
        minimumWidth = 0
        background = rounded(Color.parseColor(color), 8).apply {
          setStroke(dp(1), Color.rgb(150, 156, 164))
        }
        setOnClickListener { artwork.recolor(color) }
        isEnabled = false
      }.also {
        palette.addView(it, LinearLayout.LayoutParams(0, dp(48), 1f).apply {
          setMargins(dp(2), dp(4), dp(2), dp(4))
        })
      }
    }
    artwork.onSelectionChanged = { selection ->
      swatches.forEach { it.isEnabled = selection }
    }
    content.addView(palette)
    share = button("Share SVG", ::shareSvg)
    reset = button("Reset") {
      artwork.resetEdits()
      status.text = "Original SVG restored."
    }
    content.addView(LinearLayout(this).apply {
      addView(share, LinearLayout.LayoutParams(0, -2, 1f))
      addView(reset, LinearLayout.LayoutParams(0, -2, 1f))
    }, LinearLayout.LayoutParams(-1, -2))
    setContentView(content)
    updateControls()
  }

  private fun dp(value: Int) = (value * resources.displayMetrics.density).roundToInt()

  private companion object {
    const val PICK_IMAGE = 1
  }
}
