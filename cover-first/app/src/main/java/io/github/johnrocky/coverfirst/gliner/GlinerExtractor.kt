// GLiNER2.5 Small Android reference (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.coverfirst.gliner

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.Closeable
import java.io.File

/**
 * Android orchestration of the published `host_runtime.py:HostRuntime.prepare/decode` contract,
 * whose tokenizer and sparse math come from gliner2 2.0.0. Five float32 inputs enter LiteRT:
 * embeddings `[1,N,384]`, attention `[1,N]`, text routing `[1,T,N]`, query routing `[1,5,N]` and
 * text mask `[1,T]`; one `[1,1,1,1108*T+4574]` float32 buffer returns to the host decoder.
 *
 * CoverEngine owns the CPU runtime and calls this extractor on its single worker.
 * Windows N/T = 128/48, 256/192 and 512/384 are selected without truncation.
 * The three graph-contract JSON files are read from filesDir. The small, unchanged checkpoint
 * config is bundled as `gliner_config.json`. Result offsets count Unicode code points.
 */
class GlinerExtractor(context: Context, private val filesDir: File, private val environment: Environment, private val profileDecoder: Boolean = false) : Closeable {
  enum class Backend(val accelerator: Accelerator, val precision: String) {
    CPU(Accelerator.CPU, "FP32"),
  }

  /**
   * Millisecond wall-clock phases of the host/graph/host pipeline. [graphMs] includes the first
   * input-buffer write through output readback because `CompiledModel.run()` only enqueues work.
   * Compilation and untimed warm-up are excluded from this internal timing.
   */
  data class Timing(
    val tokenizeEmbedMs: Double,
    val graphMs: Double,
    val decodeMs: Double,
    val writeMs: Double,
    val enqueueMs: Double,
    val readbackMs: Double,
  )

  /**
   * Completed `HostRuntime.prepare/decode` equivalent, including source code-point spans and actual
   * capacity/length metadata. [window] counts encoded slots N, including the schema; [textWords]
   * counts upstream splitter words, which have a separate T capacity.
   */
  data class Result(
    val text: String,
    val spans: List<GlinerDecoder.Span>,
    val backend: Backend,
    val window: Int,
    val encodedTokens: Int,
    val textWords: Int,
    val timing: Timing,
    val decoderStagesMs: Map<String, Double> = emptyMap(),
  )

  private data class Key(val window: Int, val backend: Backend)

  private class Graph(
    val model: CompiledModel,
    val inputs: Map<String, TensorBuffer>,
    val outputs: Map<String, TensorBuffer>,
    var warmed: Boolean = false,
  ) : Closeable {
    override fun close() {
      try {
        (inputs.values + outputs.values).forEach { it.close() }
      } finally {
        model.close()
      }
    }
  }

  private val graphs = linkedMapOf<Key, Graph>()
  private val inputBuilder: GlinerInputs
  private val decoder: GlinerDecoder
  private val embeddingTable: GlinerInputs.EmbeddingTable
  private var closed = false

  init {
    // Check the complete installation, including lazy windows, before opening resources.
    REQUIRED_FILES.forEach { requireFile(it) }
    val embeddings = requireFile("word_embeddings_fp32.bin")
    require(embeddings.length() == 196_624_896L) {
      "Invalid word_embeddings_fp32.bin size."
    }
    inputBuilder = GlinerInputs(GlinerTokenizer(requireFile("gliner_vocab.json")))
    val config = context.assets.open("gliner_config.json").bufferedReader().use { it.readText() }
    decoder = GlinerDecoder(filesDir, config, profileDecoder)
    embeddingTable = GlinerInputs.EmbeddingTable(embeddings)
  }

  /**
   * Compiles s128 before interactive startup warm-up or fixture validation. Larger windows remain
   * lazy to avoid paying compilation and memory costs before the host contract needs them.
   */
  fun initialize(backend: Backend = Backend.CPU) = run {
    checkOpen()
    graph(GlinerInputs.WINDOWS.first(), backend)
    Unit
  }

  // Only capacity errors signal a split. Other contract failures must surface.
  fun fits(text: String): Boolean = try {
    inspectInputs(text)
    true
  } catch (_: GlinerInputs.CapacityExceeded) {
    false
  }

  /**
   * Exposes the same `HostRuntime.prepare` host path used by inference for captured-input checks.
   * IDs are padded to N; text/query positions select first subwords in that sequence. Validation
   * runs outside timing, so inspecting N/T = 128/48, 256/192 or 512/384 never inflates graph
   * latency.
   */
  fun inspectInputs(text: String): GlinerInputs.Prepared = run {
    checkOpen()
    inputBuilder.prepare(text)
  }

  /**
   * Executes one untimed `HostRuntime.prepare/decode` equivalent on the smallest fitting window.
   * Explicit validation callers can warm each text; normal extraction only warms each compiled
   * window/backend once.
   */
  fun warmUp(text: String, backend: Backend) = run {
    checkOpen()
    val prepared = inputBuilder.prepare(text)
    val inputs = tensors(prepared)
    val graph = graph(prepared.window, backend)
    val packed = runGraph(graph, inputs).first
    decoder.decode(packed, prepared)
    graph.warmed = true
  }

  /**
   * Repeats the full `HostRuntime.prepare/decode` path before interactive readiness. Call after
   * [initialize], on the confined model dispatcher, using the bundled English worked sentence. Each
   * pass tokenizes, reads embedding rows, runs the FP32 graph and exercises persistent decoder
   * buffers. Its results are discarded. Returns total warm-up wall time, excluding compilation.
   */
  fun warmUpForInteraction(text: String, backend: Backend): Double {
    val start = System.nanoTime()
    repeat(STARTUP_WARMUP_ITERATIONS) { warmUp(text, backend) }
    return ms(System.nanoTime() - start)
  }

  /**
   * Runs the published host/graph/host pipeline without truncation or backend fallback. The
   * smallest N/T = 128/48, 256/192 or 512/384 window must fit both encoded tokens and words.
   * Tokenize/embed, graph through readback, and sparse decode are timed separately; the
   * first call of a window includes its compilation. Returned spans use Unicode code points.
   */
  fun extract(text: String, backend: Backend = Backend.CPU, threshold: Float = 0.5f): Result = run {
    checkOpen()
    require(text.isNotBlank()) { "Enter text before extracting entities." }
    val start = System.nanoTime()
    val prepared = inputBuilder.prepare(text)
    val inputs = tensors(prepared)
    val preparedAt = System.nanoTime()
    val graph = graph(prepared.window, backend)
    val (packed, graphTimes) = runGraph(graph, inputs)
    val decodeStart = System.nanoTime()
    require(packed.size == prepared.window.packedFloatCount) { "Unexpected packed output size" }
    val spans = decoder.decode(packed, prepared, threshold)
    val finished = System.nanoTime()
    Result(
      text,
      spans,
      backend,
      prepared.window.sequenceLength,
      prepared.encodedLength,
      prepared.words.size,
      Timing(
        ms(preparedAt - start),
        graphTimes.sum(),
        ms(finished - decodeStart),
        graphTimes[0],
        graphTimes[1],
        graphTimes[2],
      ),
      decoder.profileMilliseconds(),
    )
  }

  private fun tensors(prepared: GlinerInputs.Prepared): List<FloatArray> =
    listOf(
      embeddingTable.lookup(prepared.inputIds),
      prepared.attentionMask,
      prepared.textRouting,
      prepared.queryRouting,
      prepared.textMask,
    )

  private fun graph(window: GlinerInputs.Window, backend: Backend): Graph {
    val key = Key(window.sequenceLength, backend)
    return graphs.getOrPut(key) {
      val options =
        CompiledModel.Options(backend.accelerator).apply {
          cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
        }
      val path = requireFile("gliner25_small_s${window.sequenceLength}_wfp16.tflite")
      val model = CompiledModel.create(path.absolutePath, options, environment)
      val inputs = linkedMapOf<String, TensorBuffer>()
      val outputs = linkedMapOf<String, TensorBuffer>()
      try {
        // Use the signature names explicitly instead of assuming FlatBuffer storage order.
        for (index in 0..4) {
          inputs["args_$index"] = model.createInputBuffer("args_$index", SIGNATURE)
        }
        outputs["output_0"] = model.createOutputBuffer("output_0", SIGNATURE)
        Graph(model, inputs, outputs)
      } catch (failure: Throwable) {
        (inputs.values + outputs.values).forEach { it.close() }
        model.close()
        throw failure
      }
    }
  }

  /** The measured graph interval starts before the FIRST write and ends after readback. */
  private fun runGraph(graph: Graph, inputs: List<FloatArray>): Pair<FloatArray, DoubleArray> {
    val start = System.nanoTime()
    inputs.forEachIndexed { index, values ->
      graph.inputs.getValue("args_$index").writeFloat(values)
    }
    val written = System.nanoTime()
    graph.model.run(graph.inputs, graph.outputs, SIGNATURE)
    val enqueued = System.nanoTime()
    val packed = graph.outputs.getValue("output_0").readFloat()
    val read = System.nanoTime()
    return packed to doubleArrayOf(ms(written - start), ms(enqueued - written), ms(read - enqueued))
  }

  private fun requireFile(name: String): File =
    File(filesDir, name).also {
      check(it.isFile) { "Missing $name." }
    }

  private fun checkOpen() = check(!closed) { "Extractor is closed" }

  /**
   * Releases compiled windows, native tensor buffers and the embedding channel on their owning
   * worker. The caller closes the shared Environment after all models.
   */
  override fun close() = run {
    if (!closed) {
      closed = true
      try {
        graphs.values.forEach { it.close() }
      } finally {
        graphs.clear()
        embeddingTable.close()
      }
    }
  }

  companion object {
    const val LITERT_VERSION = "2.3.0"
    /**
     * Bounded startup work to move repeated host compilation and worker creation before readiness.
     * On a cold JVM, decode time stops falling after about twelve calls.
     */
    const val STARTUP_WARMUP_ITERATIONS = 12
    private const val SIGNATURE = "serving_default"
    val REQUIRED_FILES =
      listOf(
        "gliner25_small_s128_wfp16.tflite",
        "gliner25_small_s256_wfp16.tflite",
        "gliner25_small_s512_wfp16.tflite",
        "word_embeddings_fp32.bin",
        "gliner_vocab.json",
        "sparse_decoder_fp32.safetensors",
        "graph_contract_s128.json",
        "graph_contract_s256.json",
        "graph_contract_s512.json",
      )

    private fun ms(nanoseconds: Long) = nanoseconds / 1_000_000.0
  }
}
