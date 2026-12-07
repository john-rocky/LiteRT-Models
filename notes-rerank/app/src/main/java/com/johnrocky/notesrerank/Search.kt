package com.johnrocky.notesrerank

import kotlin.math.exp

enum class Graph(
  val path: String,
  val window: Int,
  val signature: String,
  val output: String,
  val dimension: Int,
) {
  SHORT("embed/hs_embed_1_L64_fp16_int8emb.tflite", 64, "serving_default", "embedding", 384),
  LONG("embed/hs_embed_1_L128_fp16_int8emb.tflite", 128, "serving_default", "embedding", 384),
  PAIR("rerank/hs_rerank_1_L128_fp16_int8emb.tflite", 128, "score_128", "score", 1),
}

fun interface GraphRunner {
  fun run(graph: Graph, ids: IntArray, mask: FloatArray): FloatArray
}

data class Answer(val document: Document, val probability: Double)

class Search(private val tokenizer: SearchTokenizer, private val runner: GraphRunner) {
  private fun infer(graph: Graph, ids: IntArray): FloatArray {
    require(ids.size <= graph.window) {
      "Question and note need ${ids.size} tokens together. Shorten one to fit 128."
    }
    val mask = FloatArray(graph.window) { if (it < ids.size) 1f else 0f }
    return runner.run(graph, ids.copyOf(graph.window), mask).also { values ->
      check(values.size == graph.dimension && values.all { it.isFinite() }) {
        "Invalid model output."
      }
    }
  }

  fun embed(text: String, encoded: (Int) -> Unit = {}): FloatArray {
    val ids = tokenizer.encode(text)
    encoded(ids.size)
    val graph = if (windowFor(ids.size) == 64) Graph.SHORT else Graph.LONG
    return infer(graph, ids)
  }

  fun find(question: String, index: List<Pair<Document, FloatArray>>) =
    Ranking.rank(embed(question), index)

  fun reorder(question: String, hits: List<Hit>, lastCall: () -> Unit = {}): List<Answer> =
    hits
      .take(10)
      .mapIndexed { index, hit ->
        val ids = tokenizer.encode(question, hit.document.text)
        val logit = infer(Graph.PAIR, ids).single().toDouble()
        if (index + 1 == minOf(10, hits.size)) lastCall()
        Answer(hit.document, 1.0 / (1.0 + exp(-logit)))
      }
      .sortedWith(compareByDescending<Answer> { it.probability }.thenBy { it.document.id })
}
