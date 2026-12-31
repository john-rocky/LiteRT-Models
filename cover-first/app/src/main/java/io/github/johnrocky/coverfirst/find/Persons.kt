package io.github.johnrocky.coverfirst.find

/** One person name as the name model gives it, before the choice by confidence. */
data class ScoredSpan(val start: Int, val end: Int, val confidence: Float)

object Persons {
    /** The name model is asked for everything above this value. */
    const val LOWEST = 0.05f
    private const val IN_A_SENTENCE = 0.3f

    /** A line that is only a name, such as the head of a chat, needs less proof than a word inside a sentence. */
    fun pick(text: String, found: List<ScoredSpan>): List<Span> = found.filter { span ->
        val from = text.lastIndexOf('\n', span.start - 1) + 1
        val to = text.indexOf('\n', span.end).let { if (it < 0) text.length else it }
        val alone = words.findAll(text.substring(from, to)).count() <= 2
        text.substring(span.start, span.end).any { it in 'A'..'Z' } &&
            span.confidence >= if (alone) LOWEST else IN_A_SENTENCE
    }.map { Span(it.start, it.end, PERSON) }

    const val PERSON = "identity.person_name"
}
