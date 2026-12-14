package io.github.johnrocky.litert.tablereader

data class Cell(val text: String, val header: Boolean)

class DocLang {
  private val finishedRows = mutableListOf<List<Cell>>()
  private var row = mutableListOf<Cell>()
  private val markup = StringBuilder()
  private val content = StringBuilder()
  private val plain = StringBuilder()
  private var kind: String? = null
  private var inside = false
  var tableFound = false
    private set
  val rows: List<List<Cell>>
    get() = if (row.isEmpty()) finishedRows.toList() else finishedRows + listOf(row.toList())
  val tags = linkedSetOf<String>()
  val textContent get() = unescape(plain.toString()).trim()

  /** Consume arbitrary token boundaries. Cell text becomes visible at its next structural tag. */
  fun append(fragment: String): Boolean {
    var changed = false
    for (ch in fragment) {
      if (markup.isNotEmpty() || ch == '<') {
        markup.append(ch)
        if (ch == '>') {
          changed = tag(markup.substring(1, markup.length - 1).trim()) || changed
          markup.setLength(0)
        }
      } else if (inside && kind != null) {
        content.append(ch)
      } else if (!tableFound) {
        plain.append(ch)
      }
    }
    return changed
  }

  private fun tag(mark: String): Boolean {
    val name = mark.takeWhile { !it.isWhitespace() }.removeSuffix("/")
    if (name == "table" && !tableFound) {
      tableFound = true
      inside = true
      return true
    }
    if (!inside) {
      if (!tableFound && name.startsWith('/') && plain.isNotEmpty() && plain.last() != '\n')
        plain.append('\n')
      return false
    }
    if (name == "location") return false
    when (name) {
      "ched", "fcel", "ecel", "lcel", "ucel", "xcel", "rhed", "srow" -> {
        tags.add(name)
        val changed = finishCell()
        kind = name
        return changed
      }
      "nl", "/table" -> {
        finishRow()
        if (name == "/table") inside = false
        return true
      }
    }
    return false
  }

  private fun finishCell(): Boolean {
    val tag = kind ?: return false
    val value = when (tag) {
      "ecel", "lcel", "ucel", "xcel" -> ""
      else -> unescape(content.toString())
    }
    row.add(Cell(value, tag == "ched" || tag == "rhed"))
    kind = null
    content.setLength(0)
    return true
  }

  private fun finishRow() {
    finishCell()
    if (row.isNotEmpty()) finishedRows.add(row)
    row = mutableListOf()
  }

  /** Preserve available text and completed rows if generation ends in mid-markup. */
  fun finish() {
    if (inside) finishRow()
    inside = false
  }

  fun tsv() = rows.joinToString("\n") { cells ->
    cells.joinToString("\t") { cell -> cell.text.replace(Regex("[\\t\\r\\n]+"), " ") }
  }

  fun html() = rows.joinToString("", "<table>", "</table>") { cells ->
    cells.joinToString("", "<tr>", "</tr>") { cell ->
      val element = if (cell.header) "th" else "td"
      val escaped = cell.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
      "<$element>$escaped</$element>"
    }
  }

  companion object {
    private val entities = Regex("&(amp|lt|gt|quot|apos|#[0-9]+|#x[0-9a-fA-F]+);")
    private fun unescape(text: String) = entities.replace(text) { match ->
      val name = match.groupValues[1]
      when (name) {
        "amp" -> "&"
        "lt" -> "<"
        "gt" -> ">"
        "quot" -> "\""
        "apos" -> "'"
        else -> {
          val cp = if (name.startsWith("#x")) name.drop(2).toIntOrNull(16) else name.drop(1).toIntOrNull()
          if (cp != null && Character.isValidCodePoint(cp)) String(Character.toChars(cp)) else match.value
        }
      }
    }
  }
}
