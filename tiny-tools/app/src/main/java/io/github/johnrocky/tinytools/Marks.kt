package io.github.johnrocky.tinytools

private val separator = Regex("""[\s_-]+""")
private val quantity = Regex(
    """(?<![\p{L}\p{Nd}])([+−-]?\p{Sc}?\s*[−-]?)(\p{Nd}+(?:\.\p{Nd}+)?)(?:\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s))?(?![\p{L}\p{Nd}])""",
    RegexOption.IGNORE_CASE
)
private val gap = Regex("""[\s:=]*(?:(?!(?:and|or)\b)[\p{L}']+[\s:=]+){0,2}""", RegexOption.IGNORE_CASE)

internal fun marks(sentence: String, tool: Tool?): List<IntRange> {
    val names: List<Pair<String, Double?>> = when (tool) {
        is Tool.Total -> tool.lines.map { it.name to it.amount }
        is Tool.Counter -> tool.counters.map { it.name to it.goal.takeIf { goal -> goal > 0 }?.toDouble() }
        is Tool.Chooser -> tool.choices.map { it to null }
        is Tool.Checklist -> tool.items.map { it to null }
        is Tool.Timer -> tool.steps.map { it.say to it.seconds?.toDouble() }
        is Tool.Calculator -> tool.inputs.map { it.name to it.value }
        else -> return emptyList()
    }
    val found = names.flatMap { (name, value) ->
        val words = name.trim().split(separator).filter { it.isNotEmpty() }.toMutableList()
        if (words.isEmpty()) return@flatMap emptyList()
        val last = words.last()
        if (last.length > 1 && last.endsWith("s", true)) words[words.lastIndex] = last.dropLast(1)
        val pattern = words.joinToString(separator.pattern) { Regex.escape(it) }
        Regex("""(?<![\p{L}\p{Nd}])$pattern(?:s)?(?![\p{L}\p{Nd}])""", RegexOption.IGNORE_CASE)
            .findAll(sentence).map { it.range to value }.toList()
    }.sortedBy { it.first.first }
    val numbers = quantity.findAll(sentence).mapNotNull { match ->
        val (sign, digits, unit) = match.destructured
        val number = try { digits.toBigDecimal().toDouble() } catch (_: NumberFormatException) { return@mapNotNull null }
        val scale = if (tool !is Tool.Timer) 1 else when (unit.firstOrNull()?.lowercaseChar()) {
            'h' -> 3600
            'm' -> 60
            else -> 1
        }
        val start = match.range.first + match.value.takeWhile { it.isWhitespace() }.length
        val value = number * scale * (if ('-' in sign || '−' in sign) -1 else 1)
        if (!value.isFinite()) return@mapNotNull null
        (start..match.range.last) to value
    }.toMutableList()
    return found.map { (name, value) ->
        val nearby = numbers.mapNotNull { (number, n) ->
            if (value != null && value != n) return@mapNotNull null
            val left = minOf(name.last, number.last) + 1
            val right = maxOf(name.first, number.first)
            if (left > right || !gap.matches(sentence.substring(left, right))) return@mapNotNull null
            if (found.any { it.first.first in left until right }) return@mapNotNull null
            number to (right - left)
        }.minByOrNull { it.second }?.first
        if (nearby == null) name else {
            numbers.removeAll { it.first == nearby }
            minOf(name.first, nearby.first)..maxOf(name.last, nearby.last)
        }
    }.distinct()
}
