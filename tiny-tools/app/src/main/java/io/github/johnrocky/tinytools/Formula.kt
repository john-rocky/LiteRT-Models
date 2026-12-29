package io.github.johnrocky.tinytools

/** Works out a formula of names, numbers, + - * / and ( ), as the model writes it for a calculator. */
class Formula private constructor(private val text: String, private val names: Map<String, Double>) {
    private var at = 0

    private fun next(): Char? {
        while (at < text.length && text[at].isWhitespace()) at++
        return text.getOrNull(at)
    }

    private fun sum(): Double {
        var value = product()
        while (true) {
            when (next()) {
                '+' -> { at++; value += product() }
                '-' -> { at++; value -= product() }
                else -> return value
            }
        }
    }

    private fun product(): Double {
        var value = factor()
        while (true) {
            when (next()) {
                '*' -> { at++; value *= factor() }
                '/' -> {
                    at++
                    val divisor = factor()
                    value = if (divisor == 0.0) Double.NaN else value / divisor
                }
                else -> return value
            }
        }
    }

    private fun factor(): Double {
        val c = requireNotNull(next()) { "the formula ends too early" }
        return when {
            c == '-' -> { at++; -factor() }
            c == '+' -> { at++; factor() }
            c == '(' -> {
                at++
                val value = sum()
                require(next() == ')') { "an open bracket" }
                at++
                value
            }
            c.isDigit() || c == '.' -> {
                val from = at
                while (at < text.length && (text[at].isDigit() || text[at] == '.')) at++
                text.substring(from, at).toBigDecimal().toDouble()
            }
            c.isLetter() || c == '_' -> {
                val from = at
                while (at < text.length && (text[at].isLetterOrDigit() || text[at] == '_')) at++
                val name = text.substring(from, at).lowercase()
                requireNotNull(names[name]) { "no input named $name" }
            }
            else -> throw IllegalArgumentException("not a plain formula")
        }
    }

    companion object {
        fun value(formula: String, inputs: Map<String, Double>): Double {
            val f = Formula(formula, inputs.mapKeys { it.key.lowercase() })
            val value = f.sum()
            require(f.next() == null) { "not a plain formula" }
            return value
        }
    }
}
