package com.talkrehearsal.demo

data class FillerMarks(val ranges: List<IntRange>, val count: Int)

object Fillers {
    private val word = Regex("""[\p{L}\p{M}\p{N}_]+(?:['’][\p{L}\p{M}\p{N}_]+)*""")
    private val fillers = setOf("uh", "um", "er", "erm", "hmm")

    fun match(text: String): FillerMarks {
        val ranges = linkedSetOf<IntRange>()
        var previous: MatchResult? = null
        var count = 0
        for (current in word.findAll(text)) {
            val last = previous
            if (current.value.lowercase() in fillers) {
                count++
                ranges += current.range
            } else if (last != null && current.value.equals(last.value, ignoreCase = true)) {
                count++
                ranges += last.range
                ranges += current.range
            }
            previous = current
        }
        return FillerMarks(ranges.toList(), count)
    }
}
