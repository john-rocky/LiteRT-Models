package com.johnrocky.askphoto

import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.StyleSpan

/** Turns the model's **bold** markers into bold text and drops the markers. An unclosed marker stays as typed. */
internal fun boldMarkdown(text: String): CharSequence {
    val out = SpannableStringBuilder()
    var i = 0
    while (i < text.length) {
        val open = text.indexOf("**", i)
        if (open < 0) break
        val close = text.indexOf("**", open + 2)
        if (close < 0) break
        out.append(text, i, open)
        val start = out.length
        out.append(text, open + 2, close)
        out.setSpan(StyleSpan(Typeface.BOLD), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        i = close + 2
    }
    out.append(text, i, text.length)
    return out
}
