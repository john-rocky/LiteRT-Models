package com.johnrocky.notesrerank

import com.google.gson.Gson
import com.google.gson.JsonParser
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import org.junit.Assert.*
import org.junit.Test

class ParityTest {
  private val models = File(checkNotNull(System.getProperty("notes.models")))
  private val assets = File(checkNotNull(System.getProperty("notes.assets")))
  private val output = File(checkNotNull(System.getProperty("notes.output"))).apply { mkdirs() }

  private fun resource(name: String) = javaClass.getResource("/$name")!!.readText()

  private val notes =
    File(assets, "notes.tsv").readLines().drop(1).associate { row ->
      val (id, text) = row.split('\t')
      id to text
    }
  private val questions =
    resource("questions.tsv").trimEnd().lines().drop(1).associate { row ->
      val (id, question) = row.split('\t')
      id to question
    }

  private fun bytes(ids: IntArray): ByteArray {
    val buffer = ByteBuffer.allocate(ids.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    buffer.asIntBuffer().put(ids)
    return buffer.array()
  }

  @Test
  fun allTokenIdsMatch() {
    val rows = resource("token-ids.tsv").trimEnd().lines().map { it.split('\t') }
    for (kind in listOf("embed", "rerank")) {
      val tokenizer = SearchTokenizer(File(models, "$kind/tokenizer.json"))
      val examples = rows.filter { it[0] == kind }
      assertEquals(480, examples.size)
      for ((_, key, expected) in examples) {
        val keys = key.split('/')
        val text = questions[keys.first()] ?: notes.getValue(keys.first())
        val actual = tokenizer.encode(text, keys.getOrNull(1)?.let(notes::getValue))
        assertArrayEquals(
          "$kind $key",
          bytes(expected.split(',').map(String::toInt).toIntArray()),
          bytes(actual),
        )
      }
    }
    println("960/960 byte-identical int32 sequences across both tokenizer files")
  }

  @Test
  fun measuredScoresMatch() {
    val paths = ModelFiles(models, File(assets, "models.tsv").inputStream()).verify()
    val python = System.getProperty("notes.python").ifBlank { "python3" }
    val process =
      ProcessBuilder(python, System.getProperty("notes.driver"), models.absolutePath)
        .redirectError(File(output, "host.log"))
        .start()
    val json = Gson()
    val records = mutableMapOf<String, Any>()
    val reference = JsonParser.parseString(resource("litert-scores.json")).asJsonObject
    var worstCos = 0.0
    var worstProb = 0.0
    var cosPair = ""
    var probPair = ""
    var sameFirst = 0
    try {
      process.outputStream.bufferedWriter().use { request ->
        val response = process.inputStream.bufferedReader()
        val runner = GraphRunner { graph, ids, mask ->
          request.write(
            json.toJson(
              listOf(graph.path, graph.signature, graph.output, graph.dimension, ids, mask)
            )
          )
          request.newLine()
          request.flush()
          json.fromJson(
            checkNotNull(response.readLine()) { "Host graph stopped. See host.log." },
            FloatArray::class.java,
          )
        }
        val search = Search(SearchTokenizer(paths.getValue("embed/tokenizer.json")), runner)
        assertEquals(384, search.embed("garden ".repeat(70).trim()).size)
        val index = notes.map { (id, text) -> Document(id, text) to search.embed(text) }
        assertEquals(40, index.size)
        assertEquals(40, questions.size)
        for ((qid, question) in questions) {
          val hits = search.find(question, index)
          val answers = search.reorder(question, hits)
          val ref = reference.getAsJsonObject(qid)
          val cosine = ref.getAsJsonObject("cosine")
          val probability = ref.getAsJsonObject("probability")
          assertEquals(cosine.keySet(), hits.map { it.document.id }.toSet())
          assertEquals(probability.keySet(), answers.map { it.document.id }.toSet())
          val expectedFirst = probability.keySet().sorted().maxBy { probability[it].asDouble }
          if (answers.first().document.id == expectedFirst) sameFirst++
          val first =
            hits.map { (doc, score) ->
              val delta = abs(score - cosine[doc.id].asDouble)
              if (delta > worstCos) {
                worstCos = delta
                cosPair = "$qid/${doc.id}"
              }
              mapOf("id" to doc.id, "cosine" to score)
            }
          val second =
            answers.map { (doc, score) ->
              val delta = abs(score - probability[doc.id].asDouble)
              if (delta > worstProb) {
                worstProb = delta
                probPair = "$qid/${doc.id}"
              }
              mapOf("id" to doc.id, "probability" to score)
            }
          records[qid] = mapOf("query" to question, "step1" to first, "step2" to second)
        }
      }
      assertEquals(0, process.waitFor())
    } finally {
      process.destroy()
      File(output, "linux-scores.json").writeText(json.toJson(records) + "\n")
    }
    val summary =
      "1600 cosines, max delta $worstCos ($cosPair)\n" +
        "400 probabilities, max delta $worstProb ($probPair)\n$sameFirst/40 matching first notes\n"
    File(output, "score-summary.txt").writeText(summary)
    print(summary)
    assertTrue(summary, worstCos <= 0.001 && worstProb <= 0.01 && sameFirst == 40)
  }
}
