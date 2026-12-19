package com.t0gamma.view

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.Button
import androidx.compose.material.CircularProgressIndicator
import androidx.compose.material.DropdownMenu
import androidx.compose.material.DropdownMenuItem
import androidx.compose.material.MaterialTheme
import androidx.compose.material.OutlinedButton
import androidx.compose.material.OutlinedTextField
import androidx.compose.material.Switch
import androidx.compose.material.Scaffold
import androidx.compose.material.Text
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.unit.dp
import com.t0gamma.ForecastView
import com.t0gamma.R
import com.t0gamma.UiState
import kotlinx.coroutines.launch

/** Paste or load a series, choose whether to hide its last 64 values, then forecast. */
@OptIn(ExperimentalComposeUiApi::class, ExperimentalFoundationApi::class)
@Composable
fun ForecastScreen(
  state: UiState,
  onSeries: (String) -> Unit,
  onHideLast64: (Boolean) -> Unit,
  onExample: () -> Unit,
  onOpenFile: () -> Unit,
  onForecast: () -> Unit,
  onDemoFrame: (UiState) -> Unit,
  modifier: Modifier = Modifier,
) {
  val enabled = !state.running && !state.loading
  val scroll = rememberScrollState()
  val forecastButton = remember { BringIntoViewRequester() }
  val keyboard = LocalSoftwareKeyboardController.current
  LaunchedEffect(state.result, state.error, state.takeIf { it.demoActive }) {
    // A drag may cancel the scroll without cancelling the demo frame acknowledgement.
    launch {
      if (state.demoPress) forecastButton.bringIntoView()
      else if (state.result != null || state.error != null) scroll.animateScrollTo(scroll.maxValue)
    }.join()
    if (state.demoActive && enabled) {
      // Start the filming pause after composition and any scroll to the result.
      withFrameNanos { }
      onDemoFrame(state)
    }
  }
  Scaffold(
    modifier = modifier.statusBarsPadding().semantics { testTagsAsResourceId = true },
    topBar = { TopAppBar(title = { Text(stringResource(R.string.app_name)) }) },
  ) { padding ->
    Column(
      modifier =
        Modifier.padding(padding)
          .fillMaxSize()
          .verticalScroll(scroll)
          .navigationBarsPadding()
          .imePadding()
          .padding(horizontal = 16.dp, vertical = 12.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      if (state.modelError != null && state.error == null && enabled) {
        Text(
          state.modelError,
          color = errorRed,
          style = MaterialTheme.typography.body2,
          modifier = Modifier.testTag("missing_files"),
        )
      }
      OutlinedTextField(
        value = state.seriesText,
        enabled = enabled,
        onValueChange = onSeries,
        label = { Text(stringResource(R.string.series_label)) },
        placeholder = { Text(stringResource(R.string.series_placeholder)) },
        maxLines = 6,
        modifier = Modifier.fillMaxWidth().heightIn(min = 96.dp).testTag("series"),
      )
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = onOpenFile, enabled = enabled, modifier = Modifier.testTag("open_file")) {
          Text(stringResource(R.string.open_file))
        }
        ExampleMenu(enabled, onExample)
        OutlinedButton(onClick = { onSeries("") }, enabled = enabled, modifier = Modifier.testTag("clear")) {
          Text(stringResource(R.string.clear))
        }
      }
      Text(stringResource(R.string.forecast_steps), style = MaterialTheme.typography.subtitle2)
      Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
        modifier =
          Modifier.fillMaxWidth()
            .toggleable(
              value = state.hideLast64,
              enabled = enabled,
              role = Role.Switch,
              onValueChange = onHideLast64,
            )
            .heightIn(min = 48.dp)
            .testTag("hide_last_64"),
      ) {
        Text(stringResource(R.string.hide_last_64))
        Switch(checked = state.hideLast64, onCheckedChange = null, enabled = enabled)
      }
      Button(
        onClick = {
          keyboard?.hide()
          onForecast()
        },
        enabled = enabled,
        modifier =
          Modifier.fillMaxWidth()
            .bringIntoViewRequester(forecastButton)
            .then(if (state.demoPress) Modifier.scale(0.96f).alpha(0.75f) else Modifier)
            .testTag("forecast"),
      ) {
        Text(stringResource(R.string.forecast))
      }
      if (!enabled) {
        val status = stringResource(if (state.running) R.string.forecasting else R.string.loading)
        Row(verticalAlignment = Alignment.CenterVertically) {
          CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
          Spacer(Modifier.width(8.dp))
          Text(status, style = MaterialTheme.typography.body2, modifier = Modifier.testTag("status"))
        }
      }
      state.error?.let { error ->
        Text(error, color = errorRed, modifier = Modifier.testTag("error"))
      }
      state.result?.let { ResultSection(it) }
    }
  }
}

@Composable
private fun ExampleMenu(enabled: Boolean, onExample: () -> Unit) {
  var expanded by remember { mutableStateOf(false) }
  Box {
    OutlinedButton(
      onClick = { expanded = true },
      enabled = enabled,
      modifier = Modifier.testTag("examples"),
    ) {
      Text(stringResource(R.string.examples))
    }
    DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
      DropdownMenuItem(
        onClick = {
          expanded = false
          onExample()
        },
        modifier = Modifier.testTag("example_daily_sales"),
      ) {
        Text(stringResource(R.string.daily_sales))
      }
    }
  }
}

@Composable
private fun ResultSection(result: ForecastView) {
  Column(verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.testTag("result")) {
    ForecastChart(result.chart, modifier = Modifier.fillMaxWidth().height(240.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
      val label = if (result.chart.hidden.isEmpty()) R.string.legend_history else R.string.legend_actuals
      LegendItem(historyGray, stringResource(label))
      LegendItem(medianBlue, stringResource(R.string.legend_median))
      LegendItem(bandBlue, stringResource(R.string.legend_band))
    }
    for (line in result.summary) {
      Text(line, style = MaterialTheme.typography.body2)
    }
    for (note in result.notes) {
      Text(note, style = MaterialTheme.typography.caption, color = Color.DarkGray)
    }
  }
}

@Composable
private fun LegendItem(color: Color, label: String) {
  Row(verticalAlignment = Alignment.CenterVertically) {
    Box(Modifier.size(12.dp).background(color))
    Spacer(Modifier.width(4.dp))
    Text(label, style = MaterialTheme.typography.caption)
  }
}
