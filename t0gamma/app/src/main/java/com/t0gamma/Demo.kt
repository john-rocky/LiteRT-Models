package com.t0gamma

import kotlinx.coroutines.delay

private const val CLEARED_MS = 1_500L
private const val LOADED_MS = 3_000L
private const val FORECAST_MS = 4_000L
private const val HIDDEN_MS = 1_500L
private const val PRESS_MS = 400L

/** Drive the screen actions and wait for the displayed state before each pause or log entry. */
internal suspend fun runDemo(
  setSeries: (String) -> Unit,
  setHideLast64: (Boolean) -> Unit,
  loadExample: () -> Unit,
  setPress: (Boolean) -> Unit,
  forecast: () -> Unit,
  awaitFrame: suspend () -> UiState,
  log: (String) -> Unit,
  pause: suspend (Long) -> Unit = { delay(it) },
) {
  suspend fun step(name: String): Boolean {
    val state = awaitFrame()
    state.error?.let {
      log("demo error $it")
      return false
    }
    log("demo step $name")
    state.result?.summary?.forEach { log("demo summary $it") }
    return true
  }

  suspend fun pressForecast() {
    setPress(true)
    awaitFrame()
    pause(PRESS_MS)
    setPress(false)
    forecast()
  }

  setSeries("")
  setHideLast64(false)
  if (!step("1 cleared")) return
  pause(CLEARED_MS)

  loadExample()
  if (!step("2 loaded")) return
  pause(LOADED_MS)

  pressForecast()
  if (!step("3 forecast")) return
  pause(FORECAST_MS)

  setHideLast64(true)
  if (!step("4 hidden")) return
  pause(HIDDEN_MS)

  pressForecast()
  if (!step("5 compared")) return
  log("demo done")
}
