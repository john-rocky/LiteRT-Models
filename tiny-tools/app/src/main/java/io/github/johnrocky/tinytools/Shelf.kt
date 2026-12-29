package io.github.johnrocky.tinytools

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.time.LocalDate
import java.util.UUID

private val daily = Regex("""\b(?:(?:a|per|each|every)\s+day|daily|today)\b""", RegexOption.IGNORE_CASE)

internal fun <T> renamed(old: List<T>, next: List<T>, name: (T) -> String, value: (T) -> Number?): Map<String, String> {
    val names = mutableMapOf<String, String>()
    val left = next.indices.toMutableSet()
    fun match(same: (Int, Int) -> Boolean) {
        for (i in old.indices) {
            val before = name(old[i])
            if (before in names) continue
            val j = left.firstOrNull { same(i, it) } ?: continue
            names[before] = name(next[j])
            left.remove(j)
        }
    }
    match { i, j -> name(old[i]) == name(next[j]) }
    match { i, j -> name(old[i]).equals(name(next[j]), ignoreCase = true) }
    match { i, j -> i == j && value(old[i]) == value(next[j]) }
    return names
}

internal data class Saved(
    val id: String,
    val wish: String,
    val kind: Kind,
    val json: String,
    val madeAt: Long,
    val words: String = wish,
    val counts: Map<String, Long> = emptyMap(),
    val ticks: Set<String> = emptySet(),
    val numbers: Map<String, String> = emptyMap(),
    val pick: String? = null,
    val roll: List<Int> = emptyList(),
    val run: TimerRun? = null,
    val sign: String? = moneySign(wish),
    val countDay: LocalDate? = null,
    /** The names of the numbers that were typed where a comma begins the decimals: they keep their meaning when the phone's region changes. */
    val commas: Set<String> = emptySet(),
) {
    val tool = Tool.finished(kind, json)
    private val isDaily = tool is Tool.Counter && listOf(wish, words, tool.title.orEmpty()).any(daily::containsMatchIn)

    fun countsOn(today: LocalDate): Map<String, Long> =
        if (isDaily && countDay != null && countDay != today) emptyMap() else counts

    fun counted(name: String, amount: Long, today: LocalDate): Saved {
        val current = countsOn(today)
        return copy(countDay = today, counts = current + (name to ((current[name] ?: 0L) + amount)))
    }

    fun jsonForChange(): String {
        if (tool !is Tool.Calculator || numbers.isEmpty()) return json
        // Keep slashes out of JSONObject.quote, which escapes them on Android.
        fun quote(text: String?) = text.orEmpty().split('/').joinToString("/", "\"", "\"") { JSONObject.quote(it).removeSurrounding("\"") }
        val inputs = tool.inputs.joinToString(",") { input ->
            val value = numbers[input.name]?.let { typedNumber(it, input.name in commas) } ?: input.value
            val digits = value.toBigDecimal().stripTrailingZeros().toPlainString()
            """{"name":${quote(input.name)},"value":$digits}"""
        }
        return """{"title":${quote(tool.title)},"inputs":[$inputs],"formula":${quote(tool.formula)},"unit":${quote(tool.unit)}}"""
    }

    /** [sent]: the typed numbers the model was given. What was typed since then stays. */
    fun changed(json: String, words: String, now: Long, sent: Map<String, String> = numbers): Saved = when (val next = Tool.finished(kind, json)) {
        is Tool.Timer -> copy(json = json, words = words, run = run?.changed(tool as Tool.Timer, next, now))
        is Tool.Counter -> copy(json = json, words = words,
            counts = kept(renamed((tool as Tool.Counter).counters, next.counters, Count::name, Count::goal)))
        is Tool.Total -> copy(json = json, words = words,
            counts = kept(renamed((tool as Tool.Total).lines, next.lines, Amount::name, Amount::amount)))
        is Tool.Checklist -> copy(json = json, words = words, ticks = ticks.mapNotNull { next.items.same(it) }.toSet())
        is Tool.Calculator -> copy(json = json, words = words, sign = moneySign(words) ?: sign,
            numbers = numbers.filter { (name, text) -> sent[name] != text && next.inputs.any { it.name == name } })
        is Tool.Chooser -> copy(json = json, words = words, pick = pick?.let { next.choices.same(it) })
        is Tool.Dice -> copy(json = json, words = words,
            roll = roll.takeIf { it.size == next.dice && (tool as Tool.Dice).sides == next.sides }.orEmpty())
        else -> copy(json = json, words = words)
    }

    private fun kept(names: Map<String, String>) = countsOn(LocalDate.now()).mapNotNull { (name, n) ->
        names[name]?.let { it to n }
    }.toMap()

    private fun List<String>.same(name: String) = firstOrNull { it.equals(name, ignoreCase = true) }

    companion object {
        fun made(wish: String, answer: Maker.Made) =
            Saved(UUID.randomUUID().toString(), wish, answer.kind, answer.json, System.currentTimeMillis())
    }
}

internal class Shelf(dir: File) {
    private val file = File(dir, "shelf.json")
    private val next = File(dir, "shelf.json.next")
    private var unreadable = emptyList<String>()

    fun read(): List<Saved> {
        unreadable = emptyList()
        if (!file.exists()) return emptyList()
        return try {
            val unknown = mutableListOf<String>()
            val tools = rows(file.readText().trim()).mapNotNull { row ->
                runCatching { read(JSONObject(row)) }.getOrElse { unknown.add(row); null }
            }
            unreadable = unknown
            tools.sortedByDescending { it.madeAt }
        } catch (_: Exception) {
            file.renameTo(File(file.parentFile, "shelf.json.${System.currentTimeMillis()}.broken"))
            emptyList()
        }
    }

    // Keep each unknown row's original JSON, including numbers this reader cannot represent.
    private fun rows(text: String): List<String> {
        require(text.startsWith('[') && text.endsWith(']'))
        val rows = mutableListOf<String>()
        var depth = 0
        var start = 1
        var quoted = false
        var escaped = false
        for (i in 1 until text.length) {
            val c = text[i]
            when {
                escaped -> escaped = false
                quoted && c == '\\' -> escaped = true
                c == '"' -> quoted = !quoted
                quoted -> Unit
                depth == 0 && (c == ',' || c == ']') -> {
                    val row = text.substring(start, i).trim()
                    if (row.isNotEmpty()) rows.add(row)
                    else require(c == ']' && start == 1)
                    if (c == ']') {
                        require(i == text.lastIndex)
                        return rows
                    }
                    start = i + 1
                }
                c == '{' || c == '[' -> depth++
                c == '}' || c == ']' -> depth--
            }
        }
        error("The shelf array did not end.")
    }

    private fun read(o: JSONObject): Saved {
        fun <T> map(key: String, value: (JSONObject, String) -> T): Map<String, T> =
            o.optJSONObject(key)?.let { values -> values.keys().asSequence().associateWith { value(values, it) } }.orEmpty()
        fun <T> list(key: String, value: (JSONArray, Int) -> T): List<T> =
            o.optJSONArray(key)?.let { a -> List(a.length()) { value(a, it) } }.orEmpty()
        val wish = o.getString("wish")
        return Saved(o.getString("id"), wish, requireNotNull(Kind.of(o.getString("kind"))), o.getString("json"),
            o.getLong("madeAt"), o.optString("words", wish), map("counts", JSONObject::getLong),
            list("ticks", JSONArray::getString).toSet(), map("numbers", JSONObject::getString),
            if (o.isNull("pick")) null else o.getString("pick"), list("roll", JSONArray::getInt),
            o.optJSONObject("run")?.let {
                TimerRun(if (it.isNull("startedAt")) null else it.getLong("startedAt"), it.getLong("spent"), it.getInt("boot"))
            }, if (o.isNull("sign")) null else o.getString("sign"),
            if (o.isNull("countDay")) null else LocalDate.parse(o.getString("countDay")), list("commas", JSONArray::getString).toSet())
    }

    fun write(tools: List<Saved>) {
        val rows = tools.map { saved ->
            JSONObject().put("id", saved.id).put("wish", saved.wish).put("kind", saved.kind.word)
                .put("json", saved.json).put("madeAt", saved.madeAt).put("words", saved.words)
                .put("counts", JSONObject(saved.counts)).put("countDay", saved.countDay?.toString()).put("ticks", JSONArray(saved.ticks))
                .put("numbers", JSONObject(saved.numbers)).put("commas", JSONArray(saved.commas)).put("sign", saved.sign).put("pick", saved.pick).put("roll", JSONArray(saved.roll))
                .put("run", saved.run?.let { JSONObject().put("startedAt", it.startedAt).put("spent", it.spent).put("boot", it.boot) })
                .toString()
        }
        next.writeText((rows + unreadable).joinToString(",", "[", "]"))
        if (!next.renameTo(file)) throw IOException("The shelf could not be saved.")
    }
}
