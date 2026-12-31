// Ported to Kotlin from LiquidAI/LFM2.5-Encoder-350M-PII-Detector (LFM Open License v1.0, see licenses/LFM-1.0.txt). Changed: rewritten in Kotlin.
package io.github.johnrocky.coverfirst.find

internal object ContextCued {
    private const val LOGIN = "developer.login_credentials"
    private const val PASSWORD = "credential.password"
    private const val USERNAME = "online.username"
    private const val WINDOW = 24
    private val gap = py("""[\s:#=.\-/()　：№\"']{0,24}""")

    private data class Candidate(val span: Span, val priority: Int, val length: Int)

    private fun MutableList<Candidate>.offer(text: String, span: Span, priority: Int) {
        val length = text.points(span.start, span.end)
        if (length >= 3) add(Candidate(span, priority, length))
    }

    private fun resolve(candidates: List<Candidate>): List<Span> {
        val ranked = candidates.sortedWith(
            compareByDescending<Candidate> { it.priority }.thenByDescending { it.length }
        )
        val result = mutableListOf<Span>()
        for ((span) in ranked) {
            if (result.none(span::overlaps)) result.add(span)
        }
        return result.sortedWith(spanOrder)
    }

    private fun Char.isIdEdge() = this in 'A'..'Z' || this in 'a'..'z' || this in '0'..'9'

    private fun Span.trimmed(text: String): Span {
        var s = start
        var e = end
        while (s < e && !text[s].isIdEdge()) s++
        while (e > s && !text[e - 1].isIdEdge()) e--
        return Span(s, e, type)
    }

    private fun continuesId(chunk: String): Boolean {
        if (digit.containsMatchIn(chunk)) return true
        val word = chunk.trimEnd { it in ".:#-/" }
        if (word.lowercase() in CuePatterns.connectors) return true
        if (CuePatterns.lowerWord.matches(word)) return false
        return word.any(Char::isUpperCase) && word.none(Char::isLowerCase)
    }

    private fun boundValue(text: String, span: Span): Span {
        // Always keep the first chunk. Stop before prose on the same line.
        val parts = text.substring(span.start, span.end).split(' ')
        var end = span.start + parts.first().length
        for (i in 1 until parts.size) {
            if (!continuesId(parts[i])) break
            end += 1 + parts[i].length
        }
        return span.copy(end = end).trimmed(text)
    }

    private fun plausible(type: String, value: String, separator: String): Boolean {
        if (value.points() < 3) return false
        if (type !in CuePatterns.lettersAllowed && !digit.containsMatchIn(value)) return false
        if (CuePatterns.version.matches(value.replace(" ", ""))) return false
        return when (type) {
            USERNAME -> ' ' !in value && !CuePatterns.proseWord.matches(value) &&
                (':' in separator || '=' in separator || value.startsWith('@'))
            LOGIN -> !CuePatterns.proseWord.matches(value) && !allLowerLetters(value)
            PASSWORD -> ' ' !in value && value.lowercase() !in CuePatterns.passwordWords
            else -> true
        }
    }

    private fun allLowerLetters(value: String): Boolean {
        var lower = false
        var i = 0
        while (i < value.length) {
            val cp = value.codePointAt(i)
            if (!Character.isLetter(cp) || Character.isUpperCase(cp) || Character.isTitleCase(cp)) {
                return false
            }
            if (Character.isLowerCase(cp)) lower = true
            i += Character.charCount(cp)
        }
        return lower
    }

    private fun valueAfter(text: String, type: String, cueEnd: Int): Span? {
        val sep = CuePatterns.separator.matchAt(text, cueEnd)!!.value
        val start = cueEnd + sep.length
        val span = if (type == PASSWORD || type == LOGIN) {
            val range = CuePatterns.passwordValue.matchAt(text, start)?.groups?.get(1)?.range ?: return null
            Span(range.first, range.last + 1, type)
        } else {
            val match = CuePatterns.idValue.matchAt(text, start) ?: return null
            boundValue(text, match.span(type).trimmed(text))
        }
        return span.takeIf { plausible(type, text.substring(it.start, it.end), sep) }
    }

    fun ids(text: String): List<Span> {
        val candidates = mutableListOf<Candidate>()
        for ((type, pattern) in CuePatterns.ids) {
            for (cue in pattern.findAll(text)) {
                val span = valueAfter(text, type, cue.range.last + 1) ?: continue
                candidates.offer(text, span, cue.value.points())
            }
        }
        // A complete pair takes precedence over the two individual fields.
        for (match in CuePatterns.loginPair.findAll(text)) {
            candidates.offer(text, match.span(LOGIN).trimmed(text), 9999)
        }
        for (match in CuePatterns.connectionPassword.findAll(text)) {
            val range = match.groups[1]!!.range
            candidates.offer(text, Span(range.first, range.last + 1, PASSWORD), 5000)
        }
        return resolve(candidates)
    }

    fun fields(text: String): List<Span> {
        val candidates = mutableListOf<Candidate>()
        for ((type, pattern) in CuePatterns.fieldCues) {
            val shape = CuePatterns.fieldShapes.getValue(type)
            for (cue in pattern.findAll(text)) {
                val start = cue.range.last + 1
                val size = minOf(WINDOW, text.points(start, text.length))
                val window = text.substring(start, text.offsetByCodePoints(start, size))
                val match = shape.find(window) ?: continue
                if (gap.matches(window.substring(0, match.range.first))) {
                    candidates.offer(text, match.span(type, start), cue.value.points() + 100)
                }
            }
        }
        for (match in CuePatterns.bareAmount.findAll(text)) {
            candidates.offer(text, match.span("financial.amount"), 50)
        }
        return resolve(candidates)
    }
}
