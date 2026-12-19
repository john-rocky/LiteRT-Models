package com.t0gamma

const val HORIZON = 64
const val QUANTILES = 21
private const val HISTORY = 128
private const val P10 = 2
private const val MEDIAN = 10
private const val P90 = 18

/** Chart data in the original series units. Hidden values align with the forecast from step one. */
class ForecastChartData(series: ParsedSeries, quantiles: FloatArray) {
  init {
    check(quantiles.size == HORIZON * QUANTILES) {
      "Expected ${HORIZON * QUANTILES} quantiles, got ${quantiles.size}."
    }
    val invalid = quantiles.count { !it.isFinite() }
    check(invalid == 0) {
      val kind = if (quantiles.any { it.isInfinite() }) "non-finite" else "NaN"
      "The forecast is not finite on the CPU (forecast produced $invalid $kind values)."
    }
  }

  val history = series.values.copyOfRange(maxOf(0, series.values.size - HISTORY), series.values.size)
  val hidden = series.hidden
  val median = FloatArray(HORIZON) { quantiles[it * QUANTILES + MEDIAN] }
  val low = FloatArray(HORIZON) { quantiles[it * QUANTILES + P10] }
  val high = FloatArray(HORIZON) { quantiles[it * QUANTILES + P90] }

  /** Include either endpoint. Missing days keep their positions and never count as hits. */
  val insideBand = hidden.indices.count { i ->
    hidden[i].isFinite() && hidden[i] >= low[i] && hidden[i] <= high[i]
  }
}

/** Double keeps the range finite even when the endpoints are opposite float32 extremes. */
internal class ChartScale(data: ForecastChartData) {
  val lo: Double
  val hi: Double

  init {
    var min = Double.POSITIVE_INFINITY
    var max = Double.NEGATIVE_INFINITY
    for (values in listOf(data.history, data.hidden, data.median, data.low, data.high)) {
      for (v in values) {
        if (v.isFinite()) {
          min = minOf(min, v.toDouble())
          max = maxOf(max, v.toDouble())
        }
      }
    }
    if (max - min < 1e-6 * maxOf(1.0, Math.abs(max))) {
      val pad = maxOf(Math.abs(max) * 0.01, 1e-3)
      min -= pad
      max += pad
    }
    val margin = (max - min) * 0.08
    lo = min - margin
    hi = max + margin
  }

  fun fraction(value: Double) = (value - lo) / (hi - lo)

  fun gridValue(step: Int) = lo + (hi - lo) * (0.1 + 0.4 * step)
}
