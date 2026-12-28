package io.github.johnrocky.flyertocalendar

import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalTime
import java.time.Month
import java.time.MonthDay

/** What a calendar needs. [weekday] is the one printed on the flyer, when it does not fit [date]. Without a date there is nothing to add. */
data class Event(
    val title: String? = null,
    val date: LocalDate? = null,
    val start: LocalTime? = null,
    val end: LocalTime? = null,
    val place: String? = null,
    val weekday: DayOfWeek? = null,
) {
    val empty get() = date == null
}

/** Reads what the model wrote: named lines ("Title: ...", "The date is ..."), or else the lines of the flyer in their order. A field that is not there stays null. */
fun readEvent(answer: String, today: LocalDate, monthFirst: Boolean = true): Event {
    fun findDate(text: String) = findDate(text, today, monthFirst)
    val lines = answer.lineSequence().map(::plain).filter { it.isNotEmpty() }.toList()
        .let { if (it.size > 1 && it.first().endsWith(":")) it.drop(1) else it }
    val named = mutableMapOf<String, String>()
    for (line in lines) {
        val (key, value) = (field.matchEntire(line) ?: sentence.matchEntire(line))?.destructured ?: continue
        val name = names.getValue(key.lowercase())
        if (name !in named && value.isNotBlank()) named[name] = value.trim()
    }
    fun known(name: String) = named[name]?.takeUnless { nothing.matches(it) }
    if ("title" in named || "date" in named) {
        val day = known("date")?.let(::findDate)
        val time = known("time")?.let(::findTimes) ?: known("date")?.let(::findTimes)
        return Event(known("title")?.let(::unquoted), day?.date, time?.first, time?.second, known("place"), day?.odd)
    }
    val dateAt = lines.indexOfFirst { findDate(it) != null }
    // Without a date the lines are no event: nothing is better than a guess.
    if (dateAt < 0) return Event()
    val day = findDate(lines[dateAt])!!
    val time = lines.drop(dateAt).firstNotNullOfOrNull(::findTimes) ?: lines.firstNotNullOfOrNull(::findTimes)
    fun words(line: String) = findDate(line) == null && findTimes(line) == null && !onlyDays.matches(line)
    fun name(line: String) = words(line) && !venue.containsMatchIn(line) && !noName.containsMatchIn(line)
    // A name in quotation marks is the title. Else it is the last line above the date that is no place.
    val title = lines.firstOrNull { it.length > 4 && it.first() in "\"“" && it.last() in "\"”" }
        ?: lines.take(dateAt).lastOrNull(::name) ?: lines.take(dateAt).lastOrNull(::words) ?: lines.drop(dateAt).firstOrNull(::name)
    val place = lines.firstOrNull { it != title && words(it) && venue.containsMatchIn(it) }
        ?: lines.drop(dateAt + 1).firstOrNull { it != title && words(it) }
    return Event(title?.let(::unquoted), day.date, time?.first, time?.second, place, day.odd)
}

private fun plain(line: String) = line.trim().removePrefix("- ").replace(Regex("""^\*\s+"""), "").replace("**", "").trim()

private fun unquoted(text: String) = text.trim().removeSuffix(".").trim('"', '“', '”').ifBlank { text }

private val names = mapOf("title" to "title", "event" to "title", "name" to "title", "date" to "date", "day" to "date", "time" to "time",
    "place" to "place", "location" to "place", "venue" to "place", "where" to "place")
private val field = Regex("""(${names.keys.joinToString("|")})(?: of the event)?\s*:\s*(.*)""", RegexOption.IGNORE_CASE)
private val sentence = Regex("""The (title|event|name|date|time|place|location|venue)(?: of the event)? is(?: titled| called| on| at)? (.+?)\.?""", RegexOption.IGNORE_CASE)
private val nothing = Regex("""\W*(?:(?:not (?:specified|given|shown|stated|listed|provided|available|mentioned|visible)|none|n/?a|unknown|unspecified|null|insert|no (?:specific )?(?:time|date|place|location|venue|title))\b.*)?""", RegexOption.IGNORE_CASE)
private val noName = Regex("""^\d+\s|\b(?:presents?|presented by|sponsored by|directed by|admission|tickets?)\b""", RegexOption.IGNORE_CASE)
private val venue = Regex("""\b(?:theat(?:re|er)|auditorium|hall|cent(?:re|er)|library|school|church|museum|gallery|park|garden|room|stadium|arena|club|cafe|house|street|st|avenue|ave|road|rd|square)\b""", RegexOption.IGNORE_CASE)

internal class Day(val date: LocalDate, val odd: DayOfWeek?)

private const val MONTH = """(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"""
private const val WEEKDAY = """\b(mon|tue|wed|thu|fri|sat|sun)(?:s|nes|rs?|ur)?(?:days?)?\b"""
private val monthName = Regex("""\b$MONTH\s*(\d{1,2})(?:st|nd|rd|th)?\b(?:\s*,?\s*((?:19|20)\d\d)\b)?""", RegexOption.IGNORE_CASE)
// Not the minutes of "7:30 June 5".
private val dayFirst = Regex("""(?<!\d[:.])\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+$MONTH(?:\s*,?\s*((?:19|20)\d\d)\b)?""", RegexOption.IGNORE_CASE)
// 1/16 or 1/16/27, but not "24/7" and not "1/2 price".
private val digits = Regex("""(?<![\d/.$])(?!24/7)(\d{1,2})/(\d{1,2})(?:/((?:20)?\d\d))?(?![\d/]|\s*(?:price|off|hours?|miles?|cups?)\b)""", RegexOption.IGNORE_CASE)
private val weekdays = Regex(WEEKDAY, RegexOption.IGNORE_CASE)
private val onlyDays = Regex("""(?:$WEEKDAY|\b(?:and|to|at|on|only|every|eve|evenings?|nights?|mornings?|afternoons?|matinees?)\b|\W)+""", RegexOption.IGNORE_CASE)

/**
 * The first date in [text]. Without a year it is the next such day from [today] on. In "5/6" the month comes first if [monthFirst],
 * unless only the other order is a date or fits the printed weekday.
 */
internal fun findDate(text: String, today: LocalDate, monthFirst: Boolean = true): Day? {
    val printed = weekdays.find(text)?.let { found -> DayOfWeek.entries.first { it.name.startsWith(found.groupValues[1].uppercase()) } }
    fun number(month: String) = Month.entries.first { it.name.startsWith(month.uppercase()) }.value
    // The day stands before its month ("5 June 19:30") or after it ("June 5"). The one that begins first is meant; the other one counts too if it takes the same month.
    val before = dayFirst.find(text)?.let { it.range to it.destructured.let { (d, m, y) -> dateOn(number(m), d, y, today) } }
    val after = monthName.find(text)?.let { it.range to it.destructured.let { (m, d, y) -> dateOn(number(m), d, y, today) } }
    val named = listOfNotNull(before, after).sortedBy { (range, _) -> range.first }
    val dates = named.filter { (range, _) -> range.first <= named[0].first.last }.map { it.second }.ifEmpty {
        digits.find(text)?.destructured?.let { (a, b, y) -> listOf(dateOn(a.toInt(), b, y, today), dateOn(b.toInt(), a, y, today)).let { if (monthFirst) it else it.reversed() } } ?: return null
    }
    val date = dates.filterNotNull().let { all -> all.firstOrNull { it.dayOfWeek == printed } ?: all.firstOrNull() } ?: return null
    return Day(date, printed?.takeIf { it != date.dayOfWeek })
}

private fun dateOn(month: Int, day: String, year: String, today: LocalDate): LocalDate? {
    val monthDay = runCatching { MonthDay.of(month, day.toInt()) }.getOrNull() ?: return null
    if (year.isNotEmpty()) return (year.toInt() + if (year.length == 2) 2000 else 0).let { y -> monthDay.takeIf { it.isValidYear(y) }?.atYear(y) }
    return (today.year..today.year + 8).first { monthDay.isValidYear(it) && !monthDay.atYear(it).isBefore(today) }.let(monthDay::atYear)
}

private const val CLOCK = """(\d{1,2})(?:[:.](\d{2}))?"""
private const val HALF = """([ap])\.?\s?m\b\.?"""
private const val TO = """(?:-|–|—|to|until|till)"""
private val range = Regex("""\b$CLOCK\s*(?:$HALF)?\s*$TO\s*$CLOCK\s*$HALF""", RegexOption.IGNORE_CASE)
private val single = Regex("""\b$CLOCK\s*$HALF""", RegexOption.IGNORE_CASE)
private val bare = Regex("""\b(\d{1,2}):(\d{2})(?:\s*$TO\s*(\d{1,2}):(\d{2}))?\b""", RegexOption.IGNORE_CASE)
private val begins = Regex("""\b(?:starts?|begins?|show|curtain)\b""", RegexOption.IGNORE_CASE)
private val atHour = Regex("""\bat (\d{1,2})\b""", RegexOption.IGNORE_CASE)
private val late = Regex("""\b(?:eve|evenings?|nights?)\b""", RegexOption.IGNORE_CASE)
private val stage = Regex("""\b(?:show|curtain|doors)\b""", RegexOption.IGNORE_CASE)

private fun clock(hour: String, minute: String, half: String): LocalTime? {
    val h = hour.toInt()
    if (half.isNotEmpty() && h !in 1..12) return null
    return runCatching { LocalTime.of(if (half.isEmpty()) h else h % 12 + if (half.equals("p", true)) 12 else 0, minute.ifEmpty { "0" }.toInt()) }.getOrNull()
}

/** The start and, if it is there, the end. "Doors 6:30 pm, starts 7:00 pm" gives 7:00 pm. */
internal fun findTimes(text: String): Pair<LocalTime, LocalTime?>? {
    val from = begins.find(text)?.range?.last?.plus(1) ?: 0
    range.find(text, from)?.destructured?.let { (h1, m1, half1, h2, m2, half2) ->
        // "8-15 PM" is a quarter past eight, not an evening until 15 o'clock.
        if (h2.toInt() > 12) return if (m1.isEmpty() && m2.isEmpty()) clock(h1, h2, half2)?.let { it to null } else null
        val end = clock(h2, m2, half2)
        // "3 to 5 pm" begins in the afternoon, "10 to 2 pm" in the morning.
        val start = if (half1.isNotEmpty()) clock(h1, m1, half1)
        else clock(h1, m1, half2)?.takeIf { end != null && it < end } ?: clock(h1, m1, if (half2.equals("p", true)) "a" else "p")
        if (start != null) return start to end
    }
    single.find(text, from)?.destructured?.let { (h, m, half) -> clock(h, m, half)?.let { return it to null } }
    bare.find(text, from)?.destructured?.let { (h1, m1, h2, m2) ->
        // Nobody plans a flea market for 2:30 in the night: without am or pm a small number is an afternoon. "Show 8:00" is an evening, "Car show 10:00 - 3:00" is not.
        val evening = late.containsMatchIn(text)
        val start = clock(h1, m1, "")?.let { if (it.hour in 1..6 || it.hour in 7..11 && evening || it.hour in 7..8 && h2.isEmpty() && stage.containsMatchIn(text)) it.plusHours(12) else it }
        // "5:00 - 8:00" ends in the evening, not on the next morning: the end is the one that comes sooner.
        val end = if (h2.isEmpty()) null else clock(h2, m2, "")?.let { listOfNotNull(it, it.takeIf { it.hour < 12 }?.plusHours(12)) }
            ?.minByOrNull { (it.toSecondOfDay() - (start ?: it).toSecondOfDay()).mod(24 * 3600) }
        if (start != null) return start to end
    }
    atHour.find(text, from)?.groupValues?.get(1)?.let { h -> if (late.containsMatchIn(text) || h.toInt() in 1..8 && stage.containsMatchIn(text)) clock(h, "", "p")?.let { return it to null } }
    if (Regex("""\bnoon\b""", RegexOption.IGNORE_CASE).containsMatchIn(text)) return LocalTime.NOON to null
    return null
}
