package io.github.johnrocky.litert.ovisreceipt

import java.io.File

/** Ordered parts of the reference script's single user message. */
sealed interface Part {
  data class Image(val path: String) : Part

  data class Text(val text: String) : Part
}

data class ReadRequest(val image: File, val fullText: Boolean, val keys: List<String>) {
  val task = if (fullText) "document_markdown" else "kie_fields"
  val prompt = if (fullText) Receipt.DOCUMENT_MARKDOWN else Receipt.kiePrompt(keys)
  val parts = listOf(Part.Image(image.absolutePath), Part.Text(prompt))
}
