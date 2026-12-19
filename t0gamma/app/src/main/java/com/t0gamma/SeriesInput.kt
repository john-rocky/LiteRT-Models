package com.t0gamma

import java.text.Normalizer
import java.util.Locale

/** The unpadded context in time order, the optional comparison, and notes for the chart. */
class ParsedSeries(val values: FloatArray, val hidden: FloatArray, val notes: List<String>) {
  val observedCount: Int
    get() = values.count { it.isFinite() }

  /** Raw float32 input, oldest first. Preserve gaps and mark any left padding as missing. */
  fun modelContext(): FloatArray {
    val context = FloatArray(SeriesInput.MAX_CONTEXT) { Float.NaN }
    values.copyInto(context, destinationOffset = context.size - values.size)
    return context
  }
}

/** A refusal sentence for the screen. */
class InputException(message: String) : Exception(message)

/**
 * Reads a list of numbers or the last column of a table, including single-column CSV files.
 * Empty table cells, missing markers and infinite values become NaN.
 */
object SeriesInput {
  const val MAX_CONTEXT = 512
  const val MIN_VALUES = 16
  private const val MAX_INPUT = 100_000

  private val MISSING = setOf("", "nan", "na", "n/a", "null", "none", "-", "?", "inf", "-inf", "+inf")
  private val TABLE_SEPARATORS = charArrayOf(',', ';', '\t')
  private val LIST_SEPARATORS = Regex("[,;\\s]+")

  /** Check the proposed edit before displaying it. Leave number validation to Forecast. */
  fun checkSize(text: String) {
    val normalized = normalize(text)
    if (normalized.length > MAX_INPUT) fields(normalized)
  }

  /** Set aside the comparison before selecting and validating the context. */
  fun parse(text: String, hideLast64: Boolean = false): ParsedSeries {
    val fields = fields(normalize(text))
    if (fields.isEmpty()) {
      throw InputException("Paste a series first: numbers separated by commas, spaces or new lines.")
    }
    val values = FloatArray(fields.size)
    for ((index, field) in fields.withIndex()) {
      values[index] =
        value(field)
          ?: throw InputException(
            "Value ${index + 1} (\"${field.take(24)}\") is not a number. Write NaN for a missing value."
          )
    }
    if (values.size < MIN_VALUES) {
      throw InputException(
        "The series has ${values.size} values; this sample needs at least $MIN_VALUES."
      )
    }
    val end = if (hideLast64) values.size - HORIZON else values.size
    if (end < MIN_VALUES) {
      throw InputException(
        "Hiding the last $HORIZON values requires at least ${HORIZON + MIN_VALUES} values " +
          "so that $MIN_VALUES remain for the forecast."
      )
    }
    val notes = ArrayList<String>()
    if (end > MAX_CONTEXT) {
      notes.add("Only the last $MAX_CONTEXT of ${format(end)} values are the context.")
    }
    val context = values.copyOfRange(maxOf(0, end - MAX_CONTEXT), end)
    val hidden = values.copyOfRange(end, values.size)
    val parsed = ParsedSeries(context, hidden, notes)
    val observed = parsed.observedCount
    if (observed < MIN_VALUES) {
      throw InputException(
        "Only $observed of ${format(context.size)} values in the context are numbers; this " +
          "sample needs at least $MIN_VALUES observed values (empty, NaN and infinite values are " +
          "missing)."
      )
    }
    if (observed < context.size) {
      notes.add("${format(context.size - observed)} missing values in the context.")
    }
    constantValue(context)?.let { level ->
      notes.add("Every observed value is ${number(level)}.")
    }
    return parsed
  }

  /** The value when every observed value of [values] is the same, else null. */
  fun constantValue(values: FloatArray): Float? {
    var level = Float.NaN
    for (value in values) {
      if (!value.isFinite()) continue
      if (level.isNaN()) {
        level = value
      } else if (value != level) {
        return null
      }
    }
    return if (level.isNaN()) null else level
  }

  /** Strip a leading byte order mark and fold full-width numbers and separators to ASCII. */
  private fun normalize(text: String): String =
    Normalizer.normalize(text.removePrefix("\uFEFF"), Normalizer.Form.NFKC)

  private fun fields(text: String): List<String> {
    // readLine treats CRLF as one line ending and adds no row after a final terminator.
    val rows = text.reader().useLines { it.take(MAX_INPUT + 1).toList() }
    if (rows.size > MAX_INPUT) throw InputException("The input has more than ${format(MAX_INPUT)} lines.")
    val lines = rows.filter { it.isNotBlank() || '\t' in it }
    if (lines.isEmpty()) return emptyList()
    if (lines.size >= 2) {
      // Locate cell boundaries before trimming so that edge tabs retain empty cells.
      fun width(line: String) = 1 + line.count { it in TABLE_SEPARATORS }
      fun lastCell(line: String) = line.substring(line.lastIndexOfAny(TABLE_SEPARATORS) + 1).trim()
      val columns = width(lines.first())
      if (lines.all { width(it) == columns }) {
        val header = value(lastCell(lines.first())) == null
        if (columns == 1 && lines.none { LIST_SEPARATORS.containsMatchIn(it.trim()) }) {
          val column = rows.dropWhile { it.isBlank() }.dropLastWhile { it.isBlank() }.map { it.trim() }
          return if (header) column.drop(1) else column
        }
        if (columns >= 2) {
          val table = columns == 2 || header ||
            lines.any { value(it.substring(0, it.indexOfAny(TABLE_SEPARATORS))) == null }
          if (table) return lines.drop(if (header) 1 else 0).map(::lastCell)
        }
      }
    }
    val list = text.trim().splitToSequence(LIST_SEPARATORS).filter { it.isNotEmpty() }
      .take(MAX_INPUT + 1).toList()
    if (list.size > MAX_INPUT) throw InputException("The series has more than ${format(MAX_INPUT)} values.")
    return list
  }

  /** The float of [field]; NaN for a missing marker or an infinite value; null for anything else. */
  private fun value(field: String): Float? {
    val trimmed = field.trim()
    if (trimmed.lowercase(Locale.ROOT) in MISSING) return Float.NaN
    val number = trimmed.toDoubleOrNull() ?: return null
    if (trimmed.contains("Infinity", ignoreCase = true)) return Float.NaN
    val single = number.toFloat()
    return if (single.isFinite()) single else Float.NaN
  }

  private fun format(count: Int): String = String.format(Locale.US, "%,d", count)

  private fun number(value: Float): String = value.toString().removeSuffix(".0")
}
