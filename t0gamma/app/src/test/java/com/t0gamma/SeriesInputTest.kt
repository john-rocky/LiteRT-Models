package com.t0gamma

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/** The input rules and the failure sentences the screen shows. */
class SeriesInputTest {
  private fun values(count: Int) = (1..count).joinToString(", ") { "${it % 7 + 0.5}" }

  @Test
  fun readsAListSeparatedByCommasSpacesAndNewLines() {
    val parsed = SeriesInput.parse("1, 2 3\n4;5\t6 " + (7..20).joinToString(" "))
    assertArrayEquals((1..20).map { it.toFloat() }.toFloatArray(), parsed.values, 0f)
    assertTrue(parsed.notes.isEmpty())
  }

  @Test
  fun readsTheLastColumnOfATableAndSkipsTheHeader() {
    val csv = "hour,temperature_c\n" + (0 until 20).joinToString("\n") { "$it,${it * 0.5}" }
    val parsed = SeriesInput.parse(csv)
    assertEquals(20, parsed.values.size)
    assertEquals(9.5f, parsed.values[19], 0f)
  }

  @Test
  fun emptyCellsAndMarkersAreMissing() {
    val csv = "minute,reading\n" + (0 until 20).joinToString("\n") { if (it % 5 == 0) "$it," else "$it,$it" }
    val parsed = SeriesInput.parse(csv)
    assertEquals(16, parsed.observedCount)
    assertTrue(parsed.values[0].isNaN())
    val markers = SeriesInput.parse(values(16) + ", NaN, nan, NA, n/a, null, -, ?, inf, Infinity, 1e39")
    assertEquals(16, markers.observedCount)
    assertEquals(26, markers.values.size)
    assertTrue(markers.notes.any { it.startsWith("10 missing values") })
  }

  @Test
  fun keepsEmptyEdgeCellsInTabSeparatedTables() {
    val rows = (1..81).joinToString("\n") {
      when (it) {
        1 -> "\t1001"
        18 -> "18\t"
        else -> "$it\t${1000 + it}"
      }
    }
    for (header in listOf("", "day\tsales\n")) {
      val parsed = SeriesInput.parse(header + rows, hideLast64 = true)
      assertArrayEquals(FloatArray(17) { 1001f + it }, parsed.values, 0f)
      assertArrayEquals(floatArrayOf(Float.NaN, 1019f, 1020f), parsed.hidden.take(3).toFloatArray(), 0f)
    }
  }

  @Test
  fun keepsInternalBlankDaysButIgnoresTheFinalLineEnding() {
    val rows = (1..80).joinToString("\r\n", postfix = "\r\n") { if (it == 17) "" else it.toString() }
    for (header in listOf("", "sales\r\n")) {
      val parsed = SeriesInput.parse(header + rows, hideLast64 = true)
      assertEquals(16, parsed.observedCount)
      assertTrue(parsed.hidden.first().isNaN())
      assertEquals(80f, parsed.hidden.last(), 0f)
    }
  }

  @Test
  fun stripsTheByteOrderMarkBeforeHeaderDetection() {
    val parsed = SeriesInput.parse("\uFEFF" + (1..16).joinToString("\n"))
    assertArrayEquals(FloatArray(16) { it + 1f }, parsed.values, 0f)
  }

  @Test
  fun limitsListValuesBeforeEditingOrTrimmingTheContext() {
    val list = "1,".repeat(100_000)
    SeriesInput.checkSize(list)
    assertEquals(512, SeriesInput.parse(list).values.size)
    val message = "The series has more than 100,000 values."
    expectMessage(message) { SeriesInput.checkSize(list + "NaN") }
    expectMessage(message) { SeriesInput.parse(list + "1") }
  }

  @Test
  fun countsLinesIncludingBlanksButOnlyOneValuePerTableRow() {
    val table = "1\t2\r\n".repeat(100_000)
    SeriesInput.checkSize(table)
    assertEquals(512, SeriesInput.parse(table).values.size)
    val message = "The input has more than 100,000 lines."
    expectMessage(message) { SeriesInput.checkSize(table + "\n") }
    expectMessage(message) { SeriesInput.checkSize("1\n".repeat(500_000)) }
  }

  @Test
  fun refusesTextThatIsNotANumber() {
    expectMessage("Value 3 (\"abc\") is not a number. Write NaN for a missing value.") {
      SeriesInput.parse("1, 2, abc, 4")
    }
    expectMessage("Paste a series first: numbers separated by commas, spaces or new lines.") {
      SeriesInput.parse("  \n ")
    }
  }

  @Test
  fun refusesASeriesThatIsTooShort() {
    expectMessage("The series has 15 values; this sample needs at least 16.") {
      SeriesInput.parse(values(15))
    }
  }

  @Test
  fun refusesASeriesThatIsMostlyMissing() {
    val text = (0 until 100).joinToString(", ") { if (it % 10 == 0) "$it" else "NaN" }
    expectMessage(
      "Only 10 of 100 values in the context are numbers; this sample needs at least 16 observed " +
        "values (empty, NaN and infinite values are missing)."
    ) {
      SeriesInput.parse(text)
    }
  }

  @Test
  fun notesAConstantSeries() {
    val parsed = SeriesInput.parse(List(40) { "5" }.joinToString(","))
    assertEquals(
      listOf("Every observed value is 5."),
      parsed.notes,
    )
    assertNull(SeriesInput.constantValue(floatArrayOf(1f, Float.NaN, 2f)))
  }

  @Test
  fun notesALongSeries() {
    val parsed = SeriesInput.parse((0 until 9000).joinToString(" ") { "${it % 50}" })
    assertEquals(
      "Only the last 512 of 9,000 values are the context.",
      parsed.notes.first(),
    )
  }

  @Test
  fun readsTheSingleColumnSalesHeaderAndSeparatesHiddenDays() {
    val text = "sales\n" + (1..576).joinToString("\n")
    val full = SeriesInput.parse(text)
    assertTrue(full.hidden.isEmpty())
    assertEquals(65f, full.values.first(), 0f)
    assertEquals(576f, full.values.last(), 0f)

    val comparison = SeriesInput.parse(text, hideLast64 = true)
    assertArrayEquals(FloatArray(512) { it + 1f }, comparison.modelContext(), 0f)
    assertArrayEquals(FloatArray(64) { it + 513f }, comparison.hidden, 0f)
    assertTrue(comparison.notes.isEmpty())
  }

  @Test
  fun refusesTooFewValuesForComparison() {
    expectMessage(
      "Hiding the last 64 values requires at least 80 values so that 16 remain for the forecast."
    ) {
      SeriesInput.parse(values(79), hideLast64 = true)
    }
  }

  @Test
  fun excludedValuesDoNotCountTowardTheMinimum() {
    val context = values(15) + ", " + List(497) { "NaN" }.joinToString(", ")
    val text = values(16) + ", " + context + ", " + values(64)
    expectMessage(
      "Only 15 of 512 values in the context are numbers; this sample needs at least 16 observed " +
        "values (empty, NaN and infinite values are missing)."
    ) {
      SeriesInput.parse(text, hideLast64 = true)
    }
  }

  @Test
  fun readsFullWidthDigitsCommasAndMinusSigns() {
    // What a Japanese keyboard in full-width mode types for "212,-3.5,..." (U+FF10..U+FF19 digits,
    // U+FF0C comma, U+FF0E period, U+FF0D minus), written as escapes.
    val ascii = (0 until 20).joinToString(",") { if (it == 1) "-3.5" else "${200 + it}" }
    val fullWidth =
      ascii
        .map { c ->
          when (c) {
            in '0'..'9' -> (c - '0' + 0xFF10).toChar()
            ',' -> '，'
            '.' -> '．'
            '-' -> '－'
            else -> c
          }
        }
        .joinToString("")
    assertArrayEquals(SeriesInput.parse(ascii).values, SeriesInput.parse(fullWidth).values, 0f)
  }

  @Test
  fun distinguishesFullWidthSeparatorsFromJapanesePunctuation() {
    val parsed = SeriesInput.parse("１，２；３　４," + (5..16).joinToString(","))
    assertArrayEquals(FloatArray(16) { it + 1f }, parsed.values, 0f)
    for (field in listOf("1、2", "1。2")) {
      expectMessage("Value 1 (\"$field\") is not a number. Write NaN for a missing value.") {
        SeriesInput.parse("$field," + values(16))
      }
    }
  }

  @Test
  fun readsWideTablesOfNumbersAsAList() {
    val parsed = SeriesInput.parse("1,2,3,4,5,6\n7,8,9,10,11,12\n13,14,15,16,17,18")
    assertEquals(18, parsed.values.size)
  }

  private fun expectMessage(message: String, block: () -> Unit) {
    try {
      block()
      fail("no InputException")
    } catch (failure: InputException) {
      assertEquals(message, failure.message)
    }
  }
}
