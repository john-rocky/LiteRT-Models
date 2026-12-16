package io.github.johnrocky.litert.ovisreceipt

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ReceiptTest {
  @Test
  fun referencePrompts() {
    for ((task, actual) in
      mapOf(
        "document_markdown" to Receipt.DOCUMENT_MARKDOWN,
        "plain_ocr" to Receipt.PLAIN_OCR,
        "formula_recognition" to Receipt.FORMULA_RECOGNITION,
        "kie_fields" to Receipt.KIE_FIELDS,
        "kie_default" to Receipt.kiePrompt(Receipt.defaultKeys),
      )) {
      val bytes = javaClass.getResourceAsStream("/$task")!!.use { it.readBytes() }
      assertArrayEquals(task, bytes, actual.toByteArray())
    }
  }

  @Test
  fun customKeysAreLiteralJson() {
    val keys = listOf("金額", "{keys_json}", "a\nb", "\"\\")
    val expected = """["金額", "{keys_json}", "a\nb", "\"\\"]"""
    assertEquals(Receipt.KIE_FIELDS.replace("{keys_json}", expected), Receipt.kiePrompt(keys))
  }

  @Test
  fun transformsAllExifOrientations() {
    val source = Raster(3, 2, intArrayOf(1, 2, 3, 4, 5, 6))
    val layouts =
      listOf("123456", "321654", "654321", "456123", "142536", "415263", "635241", "362514")
    for ((index, expected) in layouts.withIndex()) {
      val oriented = source.oriented(index + 1)
      assertEquals(if (index < 4) 3 else 2, oriented.width)
      assertEquals(expected, oriented.pixels.joinToString(""))
    }
  }

  @Test
  fun emptyRepeatedAndInvalidAnswers() {
    val keys = Receipt.defaultKeys
    val valid = """{"store_name":"Market","date":"","total":["2.00","3.00"],"currency":null}"""
    assertEquals(
      listOf("Market", "-", "2.00, 3.00", "-"),
      Receipt.parse(valid, keys).fields!!.values.toList(),
    )
    for (raw in
      listOf("Not a receipt", "{'date':'Monday'}", "{\"date\":\"Monday\"} trailing", "[]", "")) {
      val answer = Receipt.parse(raw, keys)
      assertNull(answer.fields)
      assertEquals(raw, answer.raw)
    }
  }
}
