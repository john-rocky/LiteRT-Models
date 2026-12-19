package com.t0gamma.view

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.t0gamma.ChartScale
import com.t0gamma.ForecastChartData
import com.t0gamma.MainViewModel

/**
 * The series' last values (gray, gaps where values are missing), then the forecast: the median and
 * the 10–90 % band start at the last observed value (the band at zero width), and the dashed line
 * marks the series' last step. The y axis covers every value drawn; three labeled grid lines.
 */
@Composable
fun ForecastChart(data: ForecastChartData, modifier: Modifier = Modifier) {
  Canvas(modifier) {
    val history = data.history
    val total = history.size + data.median.size
    val scale = ChartScale(data)
    val left = 64.dp.toPx()
    val right = size.width - 8.dp.toPx()
    val top = 8.dp.toPx()
    val bottom = size.height - 8.dp.toPx()
    fun x(index: Int) = left + (right - left) * index / (total - 1).toFloat()
    fun y(value: Double) = (bottom - (bottom.toDouble() - top) * scale.fraction(value)).toFloat()
    fun y(value: Float) = y(value.toDouble())

    drawGrid(scale, left, right, ::y)
    val start = history.size
    if (start > 0) {
      val now = x(start - 1)
      drawLine(
        Color.LightGray,
        Offset(now, top),
        Offset(now, bottom),
        strokeWidth = 1.dp.toPx(),
        pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f)),
      )
    }
    // The last observed value: the band and the median line start there, across any missing steps.
    val last = history.indexOfLast { it.isFinite() }
    val anchor = if (last >= 0) Offset(x(last), y(history[last])) else null
    val band = Path()
    anchor?.let { band.moveTo(it.x, it.y) }
    for (i in data.high.indices) {
      if (i == 0 && anchor == null) band.moveTo(x(start), y(data.high[0]))
      else band.lineTo(x(start + i), y(data.high[i]))
    }
    for (i in data.low.indices.reversed()) band.lineTo(x(start + i), y(data.low[i]))
    band.close()
    drawPath(band, bandBlue)
    drawSeries(history, 0, historyGray, ::x, ::y)
    if (data.hidden.isNotEmpty()) {
      // Only connect adjacent observations across the forecast boundary.
      val previous = if (last == history.lastIndex) anchor else null
      drawSeries(data.hidden, start, historyGray, ::x, ::y, from = previous)
    }
    drawSeries(data.median, start, medianBlue, ::x, ::y, from = anchor)
  }
}

private fun DrawScope.drawSeries(
  values: FloatArray,
  offset: Int,
  color: Color,
  x: (Int) -> Float,
  y: (Float) -> Float,
  from: Offset? = null,
) {
  val path = Path()
  from?.let { path.moveTo(it.x, it.y) }
  var open = from != null
  for (i in values.indices) {
    val v = values[i]
    if (!v.isFinite()) {
      open = false
      continue
    }
    if (open) {
      path.lineTo(x(offset + i), y(v))
    } else {
      path.moveTo(x(offset + i), y(v))
      if (i == values.lastIndex || !values[i + 1].isFinite()) {
        drawCircle(color, 2.dp.toPx(), Offset(x(offset + i), y(v)))
      }
    }
    open = true
  }
  drawPath(path, color, style = Stroke(width = 1.5.dp.toPx()))
}

private fun DrawScope.drawGrid(scale: ChartScale, left: Float, right: Float, y: (Double) -> Float) {
  val paint =
    Paint().apply {
      color = Color.DarkGray.toArgb()
      textSize = 11.sp.toPx()
      isAntiAlias = true
      textAlign = Paint.Align.RIGHT
    }
  for (step in 0..2) {
    val value = scale.gridValue(step)
    val py = y(value)
    drawLine(Color(0x22000000), Offset(left, py), Offset(right, py), strokeWidth = 1f)
    drawIntoCanvas {
      it.nativeCanvas.drawText(MainViewModel.value(value), left - 6.dp.toPx(), py + 4.dp.toPx(), paint)
    }
  }
}
