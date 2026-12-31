package io.github.johnrocky.coverfirst.find

data class Span(val start: Int, val end: Int, val type: String)

data class Encoding(val ids: IntArray, val starts: IntArray, val ends: IntArray)

object Tagger {
    fun spans(text: String, enc: Encoding, labelIds: IntArray, labels: List<String>): List<Span> {
        val result = mutableListOf<Span>()
        var start = 0
        var end = 0
        var current: String? = null

        fun finish() {
            val type = current ?: return
            while (start < end && text[start].isSpace()) start++
            if (end > start) result.add(Span(start, end, type))
            current = null
        }

        for (i in enc.ids.indices) {
            val label = labels[labelIds[i]]
            if (enc.ends[i] <= enc.starts[i] || label == "O") {
                finish()
                continue
            }
            val type = label.substringAfter('-')
            if (type != current || label.startsWith("B-") || label.startsWith("S-")) {
                finish()
                current = type
                start = enc.starts[i]
            }
            end = enc.ends[i]
        }
        finish()
        return result
    }
}

object Finder {
    private val notPrivate = setOf(
        "financial.amount", "org.company_name", "online.url", "healthcare.condition",
        "healthcare.medication", "special.health_status"
    )

    fun cover(
        text: String,
        enc: Encoding,
        labelIds: IntArray,
        labels: List<String>,
        persons: List<Span>
    ): List<Span> {
        val model = Tagger.spans(text, enc, labelIds, labels)
        val found = MakersDecoder.decode(text, model).filterNot { it.type in notPrivate }
        return CoverRules.apply(text, found + persons)
    }
}
