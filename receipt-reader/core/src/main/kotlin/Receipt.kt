package io.github.johnrocky.litert.ovisreceipt

import com.google.gson.GsonBuilder
import com.google.gson.JsonElement
import com.google.gson.JsonParseException
import com.google.gson.Strictness

/** Prompt templates, greedy request limits and extraction result shared with the app. */
object Receipt {
  const val CONTEXT = 4096
  const val OUTPUT_TOKENS = 2880
  const val TOP_K = 1
  val defaultKeys = listOf("store_name", "date", "total", "currency")
  const val DOCUMENT_MARKDOWN =
    "Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
  const val PLAIN_OCR =
    "Read all the text in the image. Directly output the content.\n\nRules:\n1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.\n2. Follow the natural human reading order.\n3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.\n4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences."
  const val FORMULA_RECOGNITION =
    "Recognize and transcribe every mathematical expression in the image as LaTeX. Directly output the formula content.\n\nRules:\n1. Preserve every visible symbol, operator, delimiter, superscript, subscript, accent, matrix row, alignment, and line break without translation, paraphrasing, correction, completion, or omission.\n2. Wrap each standalone or display expression as `\$\$ ... \$\$`.\n3. If multiple standalone expressions are visible, output one `\$\$ ... \$\$` block per expression in natural reading order, separated by a single line break.\n4. Use one decoded backslash for a LaTeX command and two decoded backslashes for a LaTeX row break. JSON serialization may escape these backslashes on disk, but the decoded target must retain valid LaTeX semantics.\n5. Output formula content only. Do not output prose, explanations, translations, Markdown code fences, HTML, document-level table markup, or JSON."
  const val KIE_FIELDS =
    "Extract the values for the following keys from the image: {keys_json}. Return a JSON object using exactly these keys. Keep the values exactly as shown, use empty strings for missing values, and use arrays for repeated values. Output JSON only."

  private val json = GsonBuilder().setStrictness(Strictness.STRICT).create()

  /** Match Python json.dumps(ensure_ascii=False), including its inter-item space. */
  fun kiePrompt(keys: List<String>): String {
    val array =
      keys.joinToString(", ", "[", "]") { key ->
        buildString {
          append('"')
          for (ch in key) when (ch) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\b' -> append("\\b")
            '\u000c' -> append("\\f")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            in '\u0000'..'\u001f' -> append("\\u" + ch.code.toString(16).padStart(4, '0'))
            else -> append(ch)
          }
          append('"')
        }
      }
    return KIE_FIELDS.replace("{keys_json}", array)
  }

  data class Answer(val raw: String, val fields: Map<String, String>?)

  /** Validate the whole answer before revealing any field. Keep repeated values in order. */
  fun parse(raw: String, keys: List<String>): Answer {
    val value =
      try {
        json.fromJson(raw, JsonElement::class.java)
      } catch (_: JsonParseException) {
        null
      }
    if (value == null || !value.isJsonObject) return Answer(raw, null)
    return Answer(
      raw,
      keys.associateWith { key -> display(value.asJsonObject[key]).ifEmpty { "-" } },
    )
  }

  private fun display(value: JsonElement?): String =
    when {
      value == null || value.isJsonNull -> ""
      value.isJsonArray -> value.asJsonArray.joinToString(", ") { display(it) }
      value.isJsonPrimitive -> value.asString
      else -> value.toString()
    }
}
