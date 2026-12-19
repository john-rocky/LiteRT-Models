package com.t0gamma

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ForecastTest {
  @Test
  fun acceptsOnlyTheExactModelSize() {
    for (bytes in listOf(0L, 1_022_984_063L, 1_022_984_065L)) {
      assertEquals(ForecastEngine.WRONG_MODEL_SIZE, ForecastEngine.modelSizeError(bytes))
    }
    assertNull(ForecastEngine.modelSizeError(1_022_984_064L))
  }

  @Test
  fun padsOnTheLeftAndTrimsFromTheLeftTo512() {
    val short = FloatArray(17) { if (it == 4) Float.NaN else it - 8.5f }
    val padded = SeriesInput.parse(short.joinToString(",")).modelContext()
    assertArrayEquals(FloatArray(495) { Float.NaN } + short, padded, 0f)

    val long = (1..600).joinToString(" ")
    val trimmed = SeriesInput.parse(long).modelContext()
    assertArrayEquals(FloatArray(512) { it + 89f }, trimmed, 0f)
  }

  @Test
  fun scalesExtremeHiddenValuesWithoutOverflow() {
    val hidden = FloatArray(HORIZON) { if (it % 2 == 0) -Float.MAX_VALUE else Float.MAX_VALUE }
    val series = ParsedSeries(FloatArray(512), hidden, emptyList())
    val scale = ChartScale(ForecastChartData(series, FloatArray(HORIZON * QUANTILES)))
    assertTrue(scale.lo.isFinite() && scale.lo < -Float.MAX_VALUE)
    assertTrue(scale.hi.isFinite() && scale.hi > Float.MAX_VALUE)
    for (step in 0..2) {
      assertEquals(0.1 + 0.4 * step, scale.fraction(scale.gridValue(step)), 1e-12)
    }
    for (v in hidden) assertTrue(scale.fraction(v.toDouble()) in 0.0..1.0)
  }

  @Test
  fun countsHiddenDaysAtMatchingStepsIncludingBothBandEdges() {
    // Step i has a band from i * 100 + 2 to i * 100 + 18.
    val quantiles = FloatArray(64 * 21) { (it / 21 * 100 + it % 21).toFloat() }
    val hidden = FloatArray(64) { it * 100 + 10f }
    hidden[0] = 2f
    hidden[1] = 118f
    hidden[2] = 201f
    hidden[3] = 319f
    hidden[63] = Float.NaN
    val text = (1..512).joinToString(",") + "," + hidden.joinToString(",")
    val chart = ForecastChartData(SeriesInput.parse(text, hideLast64 = true), quantiles)

    assertArrayEquals(FloatArray(128) { it + 385f }, chart.history, 0f)
    assertArrayEquals(hidden, chart.hidden, 0f)
    assertArrayEquals(FloatArray(64) { it * 100 + 10f }, chart.median, 0f)
    assertEquals(61, chart.insideBand)
  }
}
