package io.github.johnrocky.coverfirst.find

// Python includes all numeric categories in words, and excludes combining marks.
// Spell out both sides of a boundary so Android and JVM regex engines agree.
private const val WORD = """[\p{L}\p{N}_]"""
private const val SPACE = """[\p{Z}\t-\r\u001c-\u001f\u0085]"""
// A bounded repeat also checks two UTF-16 units back on the JVM, so a
// supplementary letter or digit immediately before the boundary is visible.
private const val BOUNDARY = "(?:(?<!${WORD}{1,2})(?=$WORD)|(?<=${WORD}{1,2})(?!$WORD))"

internal fun py(pattern: String): Regex {
    val flags = if (pattern.startsWith("(?i)")) setOf(RegexOption.IGNORE_CASE) else emptySet()
    val body = pattern.removePrefix("(?i)")
        .replace("""\b""", BOUNDARY)
        .replace("""\w""", WORD)
        .replace("""\d""", """\p{Nd}""")
        .replace("""\s""", SPACE)
        .replace("""\S""", "[^$SPACE]")
    // Python's dot and end anchor treat only LF as a line break.
    return Regex("(?d)$body", flags)
}

internal fun Char.isSpace() = isWhitespace() || this == '\u0085'

internal fun String.points(start: Int = 0, end: Int = length) = codePointCount(start, end)

internal val words = py("""\S+""")
internal val digit = py("""\d""")
internal val spanOrder = compareBy(Span::start, Span::end)
internal fun Span.overlaps(other: Span) = start < other.end && end > other.start
internal fun MatchResult.span(type: String, base: Int = 0) =
    Span(base + range.first, base + range.last + 1, type)
