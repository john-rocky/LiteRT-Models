/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.hymt3.chattranslator

import android.app.Activity
import android.app.Dialog
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.animation.AlphaAnimation
import android.view.animation.Animation
import android.view.inputmethod.EditorInfo
import android.widget.*
import java.util.Locale

/** The message list scrolls independently of the header and composer. */
internal class ChatScreen(private val activity: Activity, private val share: (String) -> Unit) {
  private val ink = Color.rgb(24, 37, 54)
  private val blue = Color.rgb(31, 79, 151)
  private val muted = Color.rgb(77, 91, 106)
  private val paper = Color.rgb(250, 251, 253)
  private val grey = Color.rgb(232, 236, 241)
  private val column get() = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
  private val panel = column
  private val list = column
  private val scroll = ScrollView(activity)
  private val pair = label("", 15)
  private val badge = label("", 14, true)
  private val status = label("", 14)
  val input = EditText(activity)
  val send = button("Translate & copy")
  val paste = button("Paste as incoming")
  val settings = button("Settings")
  val language = Spinner(activity)
  val backend = Spinner(activity)
  val download = button("Download model")
  val verify = button("Verify local file")
  private val modelSize = label("Model download · 1.83 GB", 15)
  private val settingsStatus = label("", 15)
  val sheet = Dialog(activity)

  init {
    panel.isFocusableInTouchMode = true
    panel.setBackgroundColor(paper)
    panel.setOnApplyWindowInsetsListener { view, insets ->
      val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
      view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
      insets
    }
    val contact = column.apply {
      addView(label("Landlord", 24, true))
      addView(pair)
    }
    panel.addView(row().apply {
      setPadding(dp(14), dp(6), dp(8), dp(6))
      addView(contact, LinearLayout.LayoutParams(0, WRAP, 1f))
      addView(badge)
      addView(settings)
    })
    panel.addView(View(activity).apply { setBackgroundColor(grey) }, MATCH, dp(1))
    list.setPadding(dp(12), dp(8), dp(12), dp(8))
    scroll.addView(list)
    panel.addView(scroll, LinearLayout.LayoutParams(MATCH, 0, 1f))

    val composer = column.apply {
      setBackgroundColor(Color.WHITE)
      setPadding(dp(10), dp(4), dp(10), dp(6))
    }
    status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
    composer.addView(status)
    input.apply {
      hint = "Reply in English"
      textSize = 17f
      maxLines = 4
      inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
      imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
      setTextColor(ink)
    }
    composer.addView(input)
    composer.addView(row().apply {
      addView(paste, LinearLayout.LayoutParams(0, WRAP, 1f))
      addView(send, LinearLayout.LayoutParams(0, WRAP, 1f))
    })
    send.backgroundTintList = ColorStateList(
      arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf(android.R.attr.state_pressed), intArrayOf()),
      intArrayOf(grey, Color.rgb(19, 55, 109), blue)
    )
    send.setTextColor(ColorStateList(
      arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()), intArrayOf(muted, Color.WHITE)
    ))
    panel.addView(composer)
    activity.setContentView(panel)
    activity.window.setDecorFitsSystemWindows(false)
    val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
    activity.window.insetsController?.setSystemBarsAppearance(light, light)
    panel.requestFocus()

    val options = column.apply {
      setPadding(dp(20), dp(16), dp(20), dp(20))
      addView(label("Settings", 22, true))
      addView(label("Translate with English", 15))
      addView(language, MATCH, dp(48))
      addView(label("Run on", 15))
      addView(backend, MATCH, dp(48))
      addView(modelSize)
      addView(download)
      addView(verify)
      addView(settingsStatus)
      addView(button("Done").apply { setOnClickListener { sheet.dismiss() } })
    }
    sheet.setContentView(ScrollView(activity).apply { addView(options) })
    sheet.window?.apply {
      setBackgroundDrawable(shape(Color.WHITE, 16))
      setGravity(Gravity.BOTTOM)
      setLayout(MATCH, WRAP)
    }
    settings.setOnClickListener { sheet.show() }
  }

  fun showPair(other: Language) {
    pair.text = if (other == Language.CHINESE) "中文 ⇄ English" else "${other.displayName} ⇄ English"
  }

  fun connection(value: String) {
    val offline = value == "Offline"
    badge.text = value
    badge.background = shape(if (offline) Color.rgb(213, 244, 224) else grey, 16)
    badge.setTextColor(if (offline) Color.rgb(16, 93, 54) else muted)
    badge.setPadding(dp(10), dp(5), dp(10), dp(5))
  }

  fun message(value: String) {
    for (view in listOf(status, settingsStatus)) {
      view.text = value
      view.visibility = if (value.isBlank()) View.GONE else View.VISIBLE
    }
  }

  fun modelControls(model: ModelSetupVisibility, downloading: Boolean, idle: Boolean, pausing: Boolean) {
    modelSize.visibility = if (model.downloadAndSize) View.VISIBLE else View.GONE
    download.visibility = modelSize.visibility
    download.text = if (downloading) "Pause download" else "Download model"
    download.isEnabled = idle || (downloading && !pausing)
    verify.visibility = if (model.importLocal) View.VISIBLE else View.GONE
    verify.isEnabled = idle
  }

  inner class MessageView(bubble: Bubble) {
    private val body = object : LinearLayout(activity) {
      init { orientation = VERTICAL }

      override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val maxWidth = MeasureSpec.getSize(widthMeasureSpec) * 4 / 5
        super.onMeasure(MeasureSpec.makeMeasureSpec(maxWidth, MeasureSpec.AT_MOST), heightMeasureSpec)
      }
    }
    private val result = label("", 17)
    private val footer = label("", 14)
    private val offer = button("Share")
    private val outgoing = bubble.outgoing

    init {
      body.background = shape(if (outgoing) blue else grey, 17)
      body.setPadding(dp(12), dp(10), dp(12), dp(8))
      body.addView(label(bubble.original, 19).apply {
        if (outgoing) setTextColor(Color.WHITE)
        setTextIsSelectable(true)
      })
      result.background = shape(if (outgoing) Color.rgb(221, 235, 255) else Color.rgb(255, 249, 222), 10)
      result.setPadding(dp(10), dp(8), dp(10), dp(8))
      result.setTextIsSelectable(true)
      result.visibility = View.GONE
      body.addView(result, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = dp(6) })
      footer.setTextColor(if (outgoing) Color.WHITE else muted)
      offer.setOnClickListener { share(bubble.translated) }
      offer.visibility = View.GONE
      body.addView(row().apply {
        addView(footer, LinearLayout.LayoutParams(0, WRAP, 1f))
        if (outgoing) addView(offer)
      })
      list.addView(body, LinearLayout.LayoutParams(WRAP, WRAP).apply {
        gravity = if (outgoing) Gravity.END else Gravity.START
        topMargin = dp(5)
        bottomMargin = dp(5)
      })
      scrollDown()
    }

    fun update(bubble: Bubble) {
      if (bubble.waitingForFirstToken) {
        result.text = "Translating…"
        result.textSize = 14f
        result.visibility = View.VISIBLE
        result.startAnimation(AlphaAnimation(1f, 0.6f).apply {
          duration = 650
          repeatMode = Animation.REVERSE
          repeatCount = Animation.INFINITE
        })
      } else {
        result.clearAnimation()
        result.textSize = 17f
        result.text = bubble.translated
        result.visibility = if (bubble.translated.isEmpty()) View.GONE else View.VISIBLE
      }
      footer.text = bubble.error ?: bubble.totalMs?.let {
        String.format(Locale.US, "in %.1f s", it / 1000.0)
      }.orEmpty()
      offer.visibility = if (outgoing && bubble.totalMs != null) View.VISIBLE else View.GONE
      if (body === list.getChildAt(list.childCount - 1)) scrollDown()
    }
  }

  fun reset() = list.removeAllViews()

  private fun scrollDown() {
    scroll.post { scroll.scrollTo(0, list.height) }
  }

  private fun row() = LinearLayout(activity).apply { gravity = Gravity.CENTER_VERTICAL }
  private fun button(title: String) = Button(activity).apply {
    text = title
    isAllCaps = false
  }
  private fun label(value: String, sp: Int, bold: Boolean = false) = TextView(activity).apply {
    text = value
    textSize = sp.toFloat()
    setTextColor(ink)
    if (bold) setTypeface(typeface, Typeface.BOLD)
  }
  private fun dp(value: Int) = (value * activity.resources.displayMetrics.density + 0.5f).toInt()
  private fun shape(color: Int, radius: Int) = GradientDrawable().apply {
    setColor(color)
    cornerRadius = dp(radius).toFloat()
  }

  companion object {
    private const val MATCH = LinearLayout.LayoutParams.MATCH_PARENT
    private const val WRAP = LinearLayout.LayoutParams.WRAP_CONTENT
  }
}
