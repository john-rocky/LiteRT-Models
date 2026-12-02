package com.johnrocky.documentsearch

import java.text.Normalizer
import java.util.Locale
import kotlin.math.sqrt

data class Document(val id: String, val text: String)
data class Hit(val document: Document, val cosine: Double)

object Ranking {
    private val word = Regex("[a-z0-9]+")
    private fun words(text: String) = word.findAll(
        Normalizer.normalize(text, Normalizer.Form.NFKC).lowercase(Locale.ROOT)
    ).map { it.value }.toSet()

    fun sharedWordCount(question: String, docs: List<Document>): Int {
        val terms = words(question)
        return docs.count { doc -> words(doc.text).any { it in terms } }
    }

    fun score(query: FloatArray, vector: FloatArray): Double {
        require(query.size == 384 && vector.size == 384)
        var dot = 0.0
        var q2 = 0.0
        var d2 = 0.0
        for (i in query.indices) {
            val q = query[i].toDouble()
            val d = vector[i].toDouble()
            dot += q * d
            q2 += q * q
            d2 += d * d
        }
        return (dot / (sqrt(q2) * sqrt(d2))).also { require(it.isFinite()) { "Invalid embedding" } }
    }

    fun rank(query: FloatArray, documents: List<Pair<Document, FloatArray>>): List<Hit> =
        documents.map { (doc, vector) -> Hit(doc, score(query, vector)) }.sortedByDescending { it.cosine }
}

class TextTooLong(val tokens: Int) : IllegalArgumentException("$tokens tokens exceed the 128-token limit. Split the text into shorter entries.")
fun windowFor(tokens: Int): Int = when {
    tokens <= 64 -> 64
    tokens <= 128 -> 128
    else -> throw TextTooLong(tokens)
}
