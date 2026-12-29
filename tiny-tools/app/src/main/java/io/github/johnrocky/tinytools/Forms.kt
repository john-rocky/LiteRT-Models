package io.github.johnrocky.tinytools

import org.json.JSONArray
import org.json.JSONObject
import java.time.LocalDate

/** One question to the model: what it is told, the examples it sees, and the form its answer is held to. */
class Form(val system: String, val examples: List<Pair<String, String>>, val shape: String) {
    val checker by lazy { Shape(shape) }

    /** For a new tool: without the examples of changes. The model has less to read, and nothing of them can slip into the tool. */
    fun forNew() = Form(system, examples.filterNot { it.first.startsWith(Forms.CHANGE) }, shape)
}

/**
 * The instructions, examples and forms in forms.json. First the model picks one of the eight kinds, then it fills in the form of
 * that kind. They were written and tried out for Qwen3.5-4B; another model may need others.
 */
class Forms(json: String) {
    private val all = JSONObject(json)

    /** Which kind of tool? The answer is one word. */
    val pick: Form = all.getJSONObject("pick").let { Form(it.getString("system"), it.getJSONArray("examples").pairs(), it.getString("regex")) }

    /** What goes into a tool of this [kind]? The answer is JSON. */
    fun of(kind: Kind, today: LocalDate): Form = all.getJSONObject("kinds").getJSONObject(kind.word).let { form ->
        Form(form.getString("system").on(today), form.getJSONArray("examples").pairs().map { (asked, answered) -> asked.on(today) to answered.on(today) }, form.getString("schema"))
    }

    private fun JSONArray.pairs() = List(length()) { getJSONArray(it).let { pair -> pair.getString(0) to pair.getString(1) } }

    /** The countdown's instructions name the day they were written; its examples ask for the next New Year and the next March 5. */
    private fun String.on(today: LocalDate): String {
        fun next(month: Int, day: Int) = LocalDate.of(today.year, month, day).let { if (it > today) it else it.plusYears(1) }
        val trip = next(3, 5)
        return replace("Today is 2026-12-26.", "Today is $today.").replace("\"2027-01-01\"", "\"${next(1, 1)}\"")
            .replace("\"2027-03-05\"", "\"$trip\"").replace("\"2027-03-06\"", "\"${trip.plusDays(1)}\"")
    }

    companion object {
        const val CHANGE = "This tool: "

        /** The message that asks for a change of a tool that is there. */
        fun change(tool: String, words: String) = "$CHANGE$tool\nChange it: $words"
    }
}
