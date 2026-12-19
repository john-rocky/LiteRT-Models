package com.t0gamma

import androidx.compose.runtime.Immutable

/** The chart and the lines under it. */
@Immutable
data class ForecastView(val chart: ForecastChartData, val summary: List<String>, val notes: List<String>)

@Immutable
data class UiState(
  val seriesText: String = "",
  val hideLast64: Boolean = false,
  val modelError: String? = null,
  val loading: Boolean = false,
  val running: Boolean = false,
  val error: String? = null,
  val result: ForecastView? = null,
  val demoActive: Boolean = false,
  val demoPress: Boolean = false,
)
