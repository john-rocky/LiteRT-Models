package io.github.johnrocky.tinytools

import org.json.JSONArray
import org.json.JSONObject
import java.math.BigDecimal
import java.time.LocalDate

/** The eight kinds of tools. The app owns their screens; the model picks one and fills it in. */
enum class Kind {
    TIMER, COUNTER, TOTAL, CHOOSER, CALCULATOR, COUNTDOWN, CHECKLIST, DICE;

    val word = name.lowercase()

    companion object {
        fun of(word: String) = entries.firstOrNull { it.word == word.trim() }
    }
}

data class Step(val say: String, val seconds: Int?)
data class Count(val name: String, val goal: Int)
data class Amount(val name: String, val amount: Double?)
data class Input(val name: String, val value: Double)

/**
 * What the model wrote. While it is still writing, the parts that are not there yet are null or missing, so that a screen can show
 * the rest already.
 */
sealed interface Tool {
    val title: String?

    data class Timer(override val title: String?, val rounds: Int?, val steps: List<Step>) : Tool
    data class Counter(override val title: String?, val counters: List<Count>) : Tool
    data class Total(override val title: String?, val unit: String, val lines: List<Amount>) : Tool
    data class Chooser(override val title: String?, val choices: List<String>) : Tool
    data class Calculator(override val title: String?, val inputs: List<Input>, val formula: String?, val unit: String?) : Tool
    data class Countdown(override val title: String?, val date: LocalDate?) : Tool
    data class Checklist(override val title: String?, val items: List<String>) : Tool
    data class Dice(override val title: String?, val dice: Int?, val sides: Int?) : Tool

    companion object {
        /** The tool in [text], the model's answer so far. Null while there is nothing to show. */
        fun soFar(kind: Kind, text: String): Tool? = runCatching {
            read(kind, modelJson(closed(text) ?: return null), partial = true)
        }.getOrNull()

        /** The finished tool. Throws when it could not work: a timer without time, a sum that cannot be worked out, a day that is not in the calendar. */
        fun finished(kind: Kind, text: String): Tool {
            val tool = read(kind, modelJson(text))
            when (tool) {
                is Timer -> {
                    val steps = tool.steps.filter { (it.seconds ?: 0) > 0 }
                    require(steps.isNotEmpty()) { "a timer without time" }
                    return tool.copy(rounds = tool.rounds ?: 1, steps = steps)
                }
                is Counter -> require(tool.counters.isNotEmpty()) { "nothing to count" }
                is Total -> {
                    require(tool.lines.size in 1..8) { "a total needs one to eight lines" }
                    require(tool.lines.all { it.amount != null && it.amount.isFinite() && tool.perTap(it).signum() != 0 }) { "no amount to add" }
                }
                is Chooser -> require(tool.choices.size > 1) { "nothing to choose from" }
                is Calculator -> {
                    val formula = requireNotNull(tool.formula)
                    require(tool.inputs.map { it.name.lowercase() }.toSet().size == tool.inputs.size) { "two inputs of one name" }
                    Formula.value(formula, tool.inputs.associate { it.name to it.value }) // throws when it cannot be read; a field at 0 may still be filled in
                }
                is Countdown -> requireNotNull(tool.date) { "no such day" }
                is Checklist -> require(tool.items.isNotEmpty()) { "an empty list" }
                is Dice -> {
                    require((tool.dice ?: 0) in 1..30 && (tool.sides ?: 0) in 2..1000) { "no such dice" }
                }
            }
            return tool
        }

        private fun read(kind: Kind, o: JSONObject, partial: Boolean = false): Tool {
            val title = o.text("title")?.trim()
            return when (kind) {
                Kind.TIMER -> Timer(title, o.number("rounds")?.also { require(it in 1..999) }, o.rows("steps") {
                    val minutes = it.number("minutes")
                    val seconds = it.number("seconds")
                    val time = if (minutes == null || seconds == null) null else (60L * minutes + seconds).also {
                        require(it in 0..86_400)
                    }.toInt()
                    Step(it.text("say").orEmpty().trim(), time)
                })
                Kind.COUNTER -> Counter(title, o.rows("counters") {
                    Count(it.text("name").orEmpty().trim(), it.number("goal") ?: 0)
                }.filter { it.name.isNotEmpty() }.distinctBy { it.name.lowercase() })
                Kind.TOTAL -> Total(title, o.text("unit").orEmpty().trim(), o.rows("lines") {
                    Amount(it.text("name").orEmpty().trim(), (it.opt("amount") as? Number)?.toDouble())
                }.filter { it.name.isNotEmpty() }.distinctBy { it.name.lowercase() }
                    .filter { !partial || it.amount != null && it.amount.isFinite() && it.amount != 0.0 })
                Kind.CHOOSER -> Chooser(title, o.words("choices"))
                Kind.CALCULATOR -> Calculator(title, o.rows("inputs") {
                    val name = it.text("name").orEmpty().trim()
                    if (partial && (!it.has("value") || name.isEmpty())) null else {
                        require(name.isNotEmpty()) { "an input without a name" }
                        Input(name, it.optDouble("value", 0.0))
                    }
                }.filterNotNull(), o.text("formula"), o.text("unit"))
                Kind.COUNTDOWN -> Countdown(title, o.text("date")?.let { runCatching { LocalDate.parse(it) }.getOrNull() })
                Kind.CHECKLIST -> Checklist(title, o.words("items"))
                Kind.DICE -> Dice(title, o.number("dice"), o.number("sides"))
            }
        }

        private fun JSONObject.text(key: String): String? = if (has(key)) getString(key) else null
        private fun JSONObject.number(key: String): Int? = if (!has(key)) null else try {
            BigDecimal(get(key).toString()).intValueExact()
        } catch (_: ArithmeticException) {
            throw IllegalArgumentException("$key is not a whole number in range")
        }

        // Keep the digits of whole-number fields before Android's JSON reader can round them to Double.
        private val numberFields = setOf("rounds", "minutes", "seconds", "goal", "dice", "sides")
        private val field = Regex("""("(?:[^"\\]|\\.)*")(\s*:\s*(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?))?(?=\s*[,}\]:]|$)""")

        private fun modelJson(text: String): JSONObject = JSONObject(field.replace(text) { match ->
            val (key, tail, number) = match.destructured
            if (number.isNotEmpty() && JSONArray("[$key]").getString(0) in numberFields) {
                key + tail.removeSuffix(number) + "\"$number\""
            } else match.value
        })

        private fun JSONObject.words(key: String): List<String> = optJSONArray(key)
            ?.let { a -> List(a.length()) { a.getString(it).trim() }.filter { it.isNotEmpty() }.distinctBy { it.lowercase() } }
            .orEmpty()
        private fun <T> JSONObject.rows(key: String, one: (JSONObject) -> T): List<T> = (optJSONArray(key) ?: JSONArray()).let { a -> List(a.length()) { one(a.getJSONObject(it)) } }

        /**
         * The longest readable beginning of [text], a JSON object that is still being written, with everything that is open closed.
         * A text that is still being written counts (it can be read as it grows); a number at the very end does not, for its next
         * digit may be missing.
         */
        internal fun closed(text: String): String? {
            val open = ArrayDeque<Char>()
            var best: String? = null
            var inText = false
            var escape = 0
            var stringEnd = 0
            var isKey = false // the text being read is the name of a field
            fun keep(end: Int, tail: String = "") {
                best = text.substring(0, end) + tail + open.asReversed().joinToString("")
            }
            text.forEachIndexed { i, c ->
                when {
                    escape != 0 -> {
                        escape = if (escape == -1) { if (c == 'u') 4 else 0 } else escape - 1
                        if (escape == 0) stringEnd = i + 1
                    }
                    inText && c == '\\' -> escape = -1
                    inText && c == '"' -> {
                        inText = false
                        if (!isKey) keep(i + 1)
                    }
                    inText -> stringEnd = i + 1
                    c == '"' -> {
                        inText = true
                        stringEnd = i + 1
                        isKey = open.lastOrNull() == '}' && text.substring(0, i).trimEnd().lastOrNull().let { it == '{' || it == ',' }
                    }
                    c == '{' || c == '[' -> {
                        open.addLast(if (c == '{') '}' else ']')
                        keep(i + 1)
                    }
                    c == '}' || c == ']' -> {
                        open.removeLast()
                        keep(i + 1)
                    }
                    c == ',' || c.isWhitespace() && text.getOrNull(i - 1)?.isDigit() == true -> keep(i)
                }
            }
            if (inText && !isKey) keep(stringEnd, "\"")
            return best
        }
    }
}
