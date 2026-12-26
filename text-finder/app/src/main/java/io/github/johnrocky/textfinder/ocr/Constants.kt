// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

const val DET_SIZE = 640
const val REC_H = 48
val REC_WIDTHS = listOf(320, 640, 960)
const val MAX_REC_W = 960
const val MIN_SCORE = 0.5
const val VOCAB_SIZE = 18710

// JavaScript Math.round rounds ties toward positive infinity.
internal fun jsRound(value: Double): Int = kotlin.math.floor(value + 0.5).toInt()
internal fun nowMs(): Double = System.nanoTime() / 1e6
