package com.t0gamma

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Test

class DemoTest {
  @Test
  fun waitsForEachSceneAndPressesBeforeBothForecasts() {
    assertEquals(
      listOf(
        "series=", "hide=false", "frame", "demo step 1 cleared", "pause 1500",
        "example", "frame", "demo step 2 loaded", "pause 3000",
        "press=true", "frame", "pause 400", "press=false", "forecast", "frame",
        "demo step 3 forecast", "demo summary first", "demo summary last", "pause 4000",
        "hide=true", "frame", "demo step 4 hidden", "pause 1500",
        "press=true", "frame", "pause 400", "press=false", "forecast", "frame",
        "demo step 5 compared", "demo summary hidden", "demo summary first", "demo summary last",
        "demo done",
      ),
      events(),
    )
  }

  @Test
  fun stopsOnAnExampleOrForecastError() {
    assertEquals(
      listOf(
        "series=", "hide=false", "frame", "demo step 1 cleared", "pause 1500",
        "example", "frame", "demo error read failed",
      ),
      events(loadError = "read failed"),
    )
    assertEquals(
      listOf("forecast", "frame", "demo error model failed"),
      events(forecastError = "model failed").dropWhile { it != "forecast" },
    )
  }

  private fun events(loadError: String? = null, forecastError: String? = null) = runBlocking {
    val events = mutableListOf<String>()
    val series = ParsedSeries(FloatArray(16), floatArrayOf(), emptyList())
    val chart = ForecastChartData(series, FloatArray(HORIZON * QUANTILES))
    var state = UiState()
    runDemo(
      setSeries = { events.add("series=$it") },
      setHideLast64 = {
        events.add("hide=$it")
        state = state.copy(hideLast64 = it, result = null)
      },
      loadExample = {
        events.add("example")
        state = state.copy(error = loadError)
      },
      setPress = { events.add("press=$it") },
      forecast = {
        events.add("forecast")
        val summary = if (state.hideLast64) listOf("hidden", "first", "last") else listOf("first", "last")
        val result = if (forecastError == null) ForecastView(chart, summary, emptyList()) else null
        state = state.copy(result = result, error = forecastError)
      },
      awaitFrame = {
        events.add("frame")
        state
      },
      log = { events.add(it) },
      pause = { events.add("pause $it") },
    )
    events
  }
}
