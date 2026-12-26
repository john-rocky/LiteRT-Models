package io.github.johnrocky.textfinder

import java.text.Normalizer

/** Match a query against one OCR line, ignoring case, full-width forms (a Japanese keyboard may type them) and the specified separators. */
fun normalizeSearch(text: String): String =
    Normalizer.normalize(text, Normalizer.Form.NFKC).lowercase().filterNot { it in " -_.:" }

fun matchesLine(line: String, query: String): Boolean =
    normalizeSearch(line).contains(normalizeSearch(query))

fun matchesPhoto(lines: List<String>, query: String): Boolean =
    query.isEmpty() || lines.any { matchesLine(it, query) }
