package com.t0gamma

import android.app.Application
import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Owns the model and publishes results for the series and switch setting used in each run. */
class MainViewModel(private val application: Application) : ViewModel() {
  private val engine = ForecastEngine(application)
  private val _uiState = MutableStateFlow(UiState())
  val uiState: StateFlow<UiState> = _uiState.asStateFlow()
  private val demoFrame = MutableStateFlow<UiState?>(null)

  fun refreshModel() {
    viewModelScope.launch {
      val modelError = withContext(ForecastEngine.dispatcher) { engine.refreshModelFile() }
      _uiState.update { state ->
        state.copy(
          modelError = modelError,
          error = when (state.error) {
            ForecastEngine.MISSING_FILE,
            ForecastEngine.STORAGE_UNAVAILABLE,
            ForecastEngine.WRONG_MODEL_SIZE -> modelError
            else -> state.error
          },
        )
      }
    }
  }

  fun onDemoFrame(state: UiState) {
    demoFrame.value = state
  }

  fun startDemo() {
    if (uiState.value.demoActive) return
    _uiState.update { it.copy(demoActive = true) }
    viewModelScope.launch {
      try {
        // A new intent can arrive while a previous manual operation is finishing.
        uiState.first { !it.loading && !it.running }
        runDemo(
          setSeries = ::setSeries,
          setHideLast64 = ::setHideLast64,
          loadExample = ::loadExample,
          setPress = { pressed -> _uiState.update { it.copy(demoPress = pressed) } },
          forecast = ::forecast,
          awaitFrame = { demoFrame.filterNotNull().first { it == uiState.value } },
          log = { Log.i("t0gamma", it) },
        )
      } finally {
        _uiState.update { it.copy(demoActive = false, demoPress = false) }
        demoFrame.value = null
      }
    }
  }

  fun setSeries(text: String) {
    try {
      SeriesInput.checkSize(text)
      _uiState.update { it.copy(seriesText = text, error = null, result = null) }
    } catch (failure: InputException) {
      _uiState.update { it.copy(error = failure.message, result = null) }
    }
  }

  fun setHideLast64(hide: Boolean) =
    _uiState.update { it.copy(hideLast64 = hide, error = null, result = null) }

  fun loadExample() = loadSeries("example") {
    application.assets.open("examples/daily_sales.csv").bufferedReader().use { it.readText() }
  }

  fun loadDocument(uri: Uri) = loadSeries("file") {
    val stream =
      application.contentResolver.openInputStream(uri)
        ?: throw InputException("The file could not be opened.")
    stream.use { input ->
      val bytes = input.readNBytesCompat(MAX_FILE_BYTES + 1)
      if (bytes.size > MAX_FILE_BYTES) {
        throw InputException("The file is larger than ${MAX_FILE_BYTES / 1_000_000} MB.")
      }
      String(bytes, Charsets.UTF_8)
    }
  }

  private fun loadSeries(source: String, read: () -> String) {
    _uiState.update { it.copy(loading = true, error = null, result = null) }
    viewModelScope.launch {
      val text = withContext(Dispatchers.IO) { runCatching { read().also(SeriesInput::checkSize) } }
      _uiState.update { state ->
        text.fold(
          { state.copy(loading = false, seriesText = it) },
          { state.copy(loading = false, error = "Could not read the $source: ${describe(it)}") },
        )
      }
    }
  }

  fun forecast() {
    val state = _uiState.value
    if (state.running || state.loading) return
    _uiState.update { it.copy(running = true, error = null, result = null) }
    viewModelScope.launch {
      val (outcome, modelError) =
        withContext(ForecastEngine.dispatcher) {
          runCatching {
            val series = SeriesInput.parse(state.seriesText, state.hideLast64)
            view(engine.forecast(series), series.notes)
          } to engine.refreshModelFile()
        }
      _uiState.update { current ->
        outcome.fold(
          { current.copy(running = false, result = it, modelError = modelError) },
          { failure ->
            current.copy(
              running = false,
              error = describe(failure),
              modelError = modelError,
            )
          },
        )
      }
    }
  }

  override fun onCleared() {
    // Queue cleanup behind any native call still running, even after viewModelScope is cancelled.
    CoroutineScope(SupervisorJob() + ForecastEngine.dispatcher).launch { engine.close() }
  }

  private fun view(chart: ForecastChartData, notes: List<String>): ForecastView {
    fun step(i: Int) =
      "median ${value(chart.median[i])} (10–90 %: ${value(chart.low[i])} to ${value(chart.high[i])})"

    val summary = buildList {
      if (chart.hidden.isNotEmpty()) {
        add("Hidden 64 days: ${chart.insideBand} inside the 10–90 % band")
      }
      add("Next step: ${step(0)}")
      add("Step $HORIZON: ${step(HORIZON - 1)}")
    }
    return ForecastView(chart, summary, notes)
  }

  companion object {
    private const val MAX_FILE_BYTES = 4_000_000

    fun getFactory(context: Context): ViewModelProvider.Factory =
      object : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T =
          MainViewModel(context.applicationContext as Application) as T
      }

    private fun describe(failure: Throwable): String =
      failure.message?.takeIf { it.isNotBlank() } ?: failure.javaClass.simpleName

    /** A quantile value with as many digits as its size needs. */
    fun value(v: Float): String = value(v.toDouble())

    fun value(v: Double): String {
      val magnitude = Math.abs(v)
      return when {
        magnitude >= 10_000.0 -> String.format(Locale.US, "%,.0f", v)
        magnitude >= 100.0 -> String.format(Locale.US, "%.1f", v)
        magnitude >= 1.0 || magnitude == 0.0 -> String.format(Locale.US, "%.2f", v)
        else -> String.format(Locale.US, "%.3g", v)
      }
    }

    /** Reads up to [limit] bytes (InputStream.readNBytes needs API 33). */
    private fun java.io.InputStream.readNBytesCompat(limit: Int): ByteArray {
      val out = java.io.ByteArrayOutputStream()
      val buffer = ByteArray(BUFFER_BYTES)
      while (out.size() < limit) {
        val read = read(buffer, 0, minOf(buffer.size, limit - out.size()))
        if (read < 0) break
        out.write(buffer, 0, read)
      }
      return out.toByteArray()
    }

    private const val BUFFER_BYTES = 64 * 1024
  }
}
