package com.t0gamma

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorType
import java.io.Closeable
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi

/** Load, run and close the model on [dispatcher]. Keep it compiled across forecasts. */
class ForecastEngine(private val context: Context) : Closeable {
  private var model: CompiledModel? = null
  private var fileStamp: Pair<Long, Long>? = null

  /** Resolve the folder again on each resume and forecast in case storage became available. */
  private fun modelFile(): File? = context.getExternalFilesDir(null)?.resolve(MODEL_FILE)

  /** Discard a stale compilation and return any reason the model cannot be opened. */
  fun refreshModelFile(): String? = refreshModelFile(modelFile())

  private fun refreshModelFile(file: File?): String? {
    val stamp = if (file != null && file.isFile) file.length() to file.lastModified() else null
    if (stamp != fileStamp) {
      close()
      fileStamp = stamp
    }
    return when {
      file == null -> STORAGE_UNAVAILABLE
      stamp == null -> MISSING_FILE
      else -> modelSizeError(stamp.first)
    }
  }

  fun forecast(series: ParsedSeries): ForecastChartData {
    val file = modelFile()
    refreshModelFile(file)?.let { error(it) }
    val compiled = model ?: compile(checkNotNull(file)).also { model = it }
    val quantiles =
      try {
        compiled.createInputBuffer(INPUT, SIGNATURE).use { input ->
          compiled.createOutputBuffer(OUTPUT, SIGNATURE).use { output ->
            input.writeFloat(series.modelContext())
            compiled.run(mapOf(INPUT to input), mapOf(OUTPUT to output), SIGNATURE)
            output.readFloat()
          }
        }
      } catch (failure: Exception) {
        throw IllegalStateException("The CPU failed while running the graph: ${failure.message}", failure)
      }
    return ForecastChartData(series, quantiles)
  }

  private fun compile(file: File): CompiledModel {
    val options =
      CompiledModel.Options(Accelerator.CPU).apply {
        cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
      }
    val compiled =
      try {
        CompiledModel.create(file.absolutePath, options)
      } catch (failure: Exception) {
        throw IllegalStateException("The CPU could not compile the graph: ${failure.message}", failure)
      }
    try {
      checkTensor(compiled.getInputTensorType(INPUT, SIGNATURE), INPUT, listOf(1, SeriesInput.MAX_CONTEXT))
      checkTensor(compiled.getOutputTensorType(OUTPUT, SIGNATURE), OUTPUT, listOf(1, HORIZON, QUANTILES))
      return compiled
    } catch (failure: Throwable) {
      compiled.close()
      throw failure
    }
  }

  private fun checkTensor(type: TensorType, name: String, shape: List<Int>) {
    val dimensions = type.layout?.dimensions.orEmpty()
    check(type.elementType == TensorType.ElementType.FLOAT && dimensions == shape) {
      "$MODEL_FILE: tensor $name is ${type.elementType} $dimensions, expected FLOAT $shape"
    }
  }

  override fun close() {
    model?.close()
    model = null
  }

  companion object {
    @OptIn(ExperimentalCoroutinesApi::class)
    val dispatcher = Dispatchers.Default.limitedParallelism(1)

    private const val MODEL_FILE = "t0-gamma-fp32.tflite"
    private const val SIGNATURE = "serving_default"
    private const val INPUT = "context"
    private const val OUTPUT = "quantiles"
    const val STORAGE_UNAVAILABLE =
      "External storage is unavailable. Try again when the phone can access the model folder."
    const val MISSING_FILE =
      "Model file not found: /sdcard/Android/data/com.t0gamma/files/$MODEL_FILE. Install the model with " +
        "scripts/install_to_device.sh (README), then try again."
    const val WRONG_MODEL_SIZE =
      "The model file must be 1,022,984,064 bytes. Reinstall it with scripts/install_to_device.sh " +
        "(README), then try again."

    internal fun modelSizeError(bytes: Long): String? =
      if (bytes == 1_022_984_064L) null else WRONG_MODEL_SIZE
  }
}
