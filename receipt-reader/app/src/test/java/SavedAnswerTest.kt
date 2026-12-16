package io.github.johnrocky.litert.ovisreceipt

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Test

class SavedAnswerTest {
  @Test
  fun showsTheFourValuesFromTheSavedAnswers() {
    val evidence = System.getenv("OVIS_EVIDENCE")?.let(::File)
    val expected =
      mapOf(
        "receipt" to listOf("KORN & KANNE", "21.11.2026", "26,57", "EUR"),
        "table" to listOf("-", "-", "-", "-"),
      )
    for ((name, displayed) in expected) {
      val fixture =
        javaClass.getResourceAsStream("/answers/$name.txt")!!.bufferedReader().use { it.readText() }
      val raw = evidence?.let { File(it, "$name/kie_fields.txt").readText() } ?: fixture
      assertEquals(name, fixture, raw)
      val answer = Receipt.parse(raw, Receipt.defaultKeys)
      assertEquals(name, Receipt.defaultKeys, answer.fields!!.keys.toList())
      assertEquals(name, displayed, answer.fields!!.values.toList())
      assertEquals(name, raw, answer.raw)
    }
  }
}
