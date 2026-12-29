package io.github.johnrocky.flyertocalendar

import java.time.*

private const val number = """(?<![\d./:\p{Sc}])\b\d{1,2}$ORD(?![\d\p{L}]|[.:/]\d| ?[ap]\.? ?m\b)"""
private val dates = rx("""(?:$WEEK[., ]{1,4})?(?:${iso.pattern}|${dashed.pattern}|${slash.pattern}|${dotted.pattern}|""" +
    """(?:\b$MONTH ?$number|$number (?:of )?$MONTH(?!\p{L})|$number)(?:$YEAR)?)""")
private val monthWord = rx("""\b$MONTH(?!\p{L})""")
private val monthHeading = rx("""(?m)(?:^|[•|:–—] ?)\b$MONTH$YEAR[ \t]{0,4}$""")
private val yearWord = rx(YEAR)
private val run = rx("""$TO|through|thru""")
private val join = rx("""${run.pattern}|,? ?(?:and|[&+/])|,""")
private val shortDots = rx("""(?<!\d\.)\b(\d{1,2})\. ?($TO) ?(\d{1,2})(\.\d{1,2}\.(?:\d{2,4})?)""")
private val rangeTime = rx("""^$TO ?\d{1,2}(?:[:.]\d\d| ?[ap]\.?m| ?h| ?Uhr)""")
private class Mark(val start: Int, val end: Int, val days: List<Day>, val longRun: Boolean)

// Adjacent numbers may borrow a month in either direction. A clock cannot borrow it.
private fun marks(s: String, today: LocalDate, order: Boolean, heading: MatchResult?): List<Mark> = buildList {
    val hits = dates.findAll(s).toList()
    fun gap(i: Int) = s.substring(hits[i - 1].range.last + 1, hits[i].range.first).trim()
    var i = 0
    while (i < hits.size) {
        val first = i++
        fun clockAfter(pos: Int) = rangeTime.containsMatchIn(s.substring(pos, minOf(s.length, pos + 14)).trim())
        while (i < hits.size && join.matches(gap(i)) && !clockAfter(hits[i].range.last + 1)) i++
        val (start, end) = hits[first].range.first to hits[i - 1].range.last + 1
        val chunk = s.substring(start, end)
        val month = monthWord.find(chunk)?.value
        val year = yearWord.find(chunk)?.groupValues?.get(1)?.takeIf { monthWord.findAll(chunk).count() == 1 }
            ?: heading?.groupValues?.takeIf { month?.take(3).equals(it[1].take(3), true) }?.get(2)
        val days = mutableListOf<Day>()
        var longRun = false
        for (j in first until i) {
            val raw = hits[j].value
            val stem = yearWord.replace(raw, "")
            val full = findDate(if (month != null && year != null && stem == raw) "$raw $year" else raw, today, order)
            val d = full ?: month?.let { findDate("$stem $it ${year.orEmpty()}", today, order) } ?: continue
            val last = days.lastOrNull()?.date
            if (last != null && run.matches(gap(j))) {
                val count = d.date.toEpochDay() - last.toEpochDay()
                if (count > 6) longRun = true
                if (count !in 1..6) continue
                for (n in 1 until count) days.add(Day(last.plusDays(n), null))
            }
            days.add(d)
        }
        if (days.isNotEmpty()) add(Mark(start, end, days.distinctBy { it.date }, longRun))
    }
}

// Alternative dates and administrative deadlines do not belong in the programme.
private val other = rx("""\b(?:rain[ -]?(?:date|day|check|out)|wet weather|reserve (?:day|date)|back[ -]?up (?:day|date)|rain delay|in case of rain|""" +
    """if (?:wet|it rains|raining)|bad weather|postponed (?:to|from)|since|rsvp|r\.s\.v\.p|""" +
    """(?:book|reply|respond|reserve|register|sign up|apply|pay|order|enrol|tickets?|entries) .{0,28}\b(?:before|by|until|no later than)|deadline|early bird|""" +
    """(?:entries|registration|bookings?|applications?|tickets?|sales?|reservations?|ticket sales?) (?:close|open|start|begin|due|end|by|before|until|from|available)[sd]?|""" +
    """on sale|advance sales|box[ -]?office|office hours|office open|opening hours|last (?:entry|admission|repairs)|parking from|^last (?:bus|train|tram)(?=.{0,40}\d)|""" +
    """be seated|turnstiles|lobby opens?|park access|runs through|^through|^until|check[- ]?in|reporting time|packet pickup)\b""")
private val nonClock = rx("""(?:meet at |\p{Sc} ?|\broom )$""")
private val distance = rx("""^\d{1,3}\.\d\d (?:miles?|km)\b""")
private val military = rx("""\b(curtain|show|start) ([01]\d|2[0-3])([0-5]\d)\b""")
private val preamble = rx("""^(?:here (?:is|are)|(?:the )?(?:poster|flyer|image) text)[^\r\n]{0,100}:[ \t]{0,8}\r?\n[ \t]{0,16}\r?\n""")
private val skip = rx("""^(?:here (?:is|are)|based on|note:|the (?:poster|image)|admission|www\.|https?:|please |ages? )""")
// A credit or instruction after the last slot cannot supply its title or address.
private val credit = rx("""\b(?:presents?|(?:presented|hosted|sponsored|supported|organi[sz]ed|funded|brought to you) by|with (?:thanks to|the support of)|interpreter available|""" +
    """no admission|open to all|food stalls|licensed bar|free (?:of charge|and open|parking|for)|follow us|included|(?:over|under) \d{1,2}s?|""" +
    """no (?:cover|need|charge|registration|tickets?|.{1,24} needed)|further details|please|in English|subtitles)\b|^(?:enquiries|reservations|bring|wear|call)\b""")
private fun marginal(s: String) = aside.containsMatchIn(s) || credit.containsMatchIn(s) || notice.containsMatchIn(s) && !s.startsWith("Free ", true)
private val office = rx("""\b(?:box[ -]?office|office hours|office open|opening hours)\b""")
private val paired = rx("""(?<![:.\d])(\d{1,2})( ?(?:and|[&,/]) ?\d{1,2} ?)([ap])\.?m\b""")
private val rooms = rx("""\b(?:studio|cinema|loft|barn|chapel|lounge|gym|hotel|plaza|pavilion|campus|courtyard|salle|inn|stage|dock|pier|ballroom|green|halls|pub|bar(?=,|$)|tent|""" +
    """(?:room|hall|theat(?:re|er)|building) [a-z]|(?:park|museum|library) (?:entrance|gate)|patio|bandstand|field|foyer|""" +
    """playhouse|warehouse|kitchen|cathedral|restaurant|playground|ground|oval|station|shed|institute|food bank|(?:beach|harbou?r|quays?|marina|wharf)(?=,|$)|gardens|kino|théâtre|jardin|maison|opéra|amphitheat(?:re|er))\b""")
// A venue qualified by a locality is stronger than the institution in the masthead.
private val institution = rx("""\b(?:club|school|society|association|company|committee|parish|university)$""")
private val presenter = rx("""(?m)^([^\r\n]{1,100})\r?\npresents?\b""")
private val compound = rx("""\b(?:university|college|school|campus|museum|library|cent(?:er|re)|hotel|hospital)\b.{0,48}[•|·].{0,30}\b(?:hall|room|studio|auditorium|floor|theat(?:re|er)|wing)\b""")
private val locality = Regex("""^\p{Lu}[\p{L}\d .&’'/-]{1,60}, [\p{Lu}\d][\p{L}\d ,.&’'/-]{1,60}$""")
private val address = rx("""\b(?:street|st|road|rd|lane|ave|avenue|drive|boulevard|square|plaza)\b(?:,|$)|, [\p{L} .'-]{1,45} \d{1,5}\b""")
// In a title, "at" alone is weak evidence. A divider or a venue after it is stronger.
private val collective = rx("""^(?:(?:all|both|each) )?(?:all|both|talks|events|concerts|games|matches|sessions|performances|screenings|shows|departures|tours|workshops) (?:at|in|from) (?-i:the )?(?!English\b)(?=\p{L})""")
private val together = rx("""\b(?:both|all) (?:\p{L}{2,20} )?(?:starts?|starting|begin|beginning) (?:at )?\d""")
private val atPlace = rx("""\bat (?=[\p{L}\d])|\((?=\p{L})""")
private val noonSession = rx("""^(?:noon|midday|midnight) ?[-–—:]""")
// Access and preparation times can precede or follow the actual start.
private val access = rx("""${prep.pattern}|\b(?:viewings?|inspection|register|sign[- ]?in|(?:car )?parking opens?|""" +
    """(?:roads?|streets?|lanes?|traffic) (?:closures?|close[sd]?))\b""")
private val finish = rx("""^[ (,:•|–—-]{1,4}(?:ends?|finish(?:es)?|${access.pattern})\b""")
private val accessLine = rx("""^(?:public )?(?:${access.pattern})(?: opens?)?(?: at| from)?$""")
private val bullet = rx("""^(?:[-*•] |\d{1,2}[.)] )""")
private val split = rx("""[•|·;@]| [–—-] """)
private val filler = rx("""^(?:at|on|and|from|to|at the|daily|nightly|both days|each day|every night|each night|""" +
    """shows?|two shows|three shows|showtimes?|performances?|onwards?|(?:tour|start|show|departure|session) times|screenings?|sharp|times?|starts?|(?:first|second|third|\d{1,2}$ORD) (?:show|performance|screening)|""" +
    """doors? open|gates? open|evenings?|extra|matin[ée]es?|dates?|all (?:talks|shows|events|concerts|performances|sessions))$""")
// A numbered round or a resumption tells when the same event runs.
private val clockLabel = rx("""^(?:round \d{1,2}(?: starts| begins)?|(?:first|second|third|final) round|""" +
    """(?:play|racing|games?|service|auction|bidding|event|performance|session|show|race|match|walk|concert) (?:starts?|begins?|commences?|resumes?)|begins?|commences?|resumes?)$""")
private val activity = rx("""\b(?:weekend|festival|carnival|concert|fair|sale|show|workshop|open day|night|market)$|\b(?:tour|walk) (?:of|through|around) """)
private val description = rx("""^an? .{0,26}\b(?:comedy|play|film|drama|musical|exhibition|show)\b""")
private val cueWords = rx("""\b(?:k\.?o\.?|kick[ -]?off|(?:film|movie|show|concert|match|race) (?:starts?|begins?)|onwards?) {0,3}(?=\||$)""")
private val edges = rx("""^(?:and |at |meet at |venue: |place: )| (?:at|from|and|on)$""")
// "Race HQ opens", "START GUN", "be seated by": how one event runs, not an item of a programme.
private val steps = rx("""${prep.pattern}|${begin.pattern}|${opens.pattern}|\bby (?=\d)""")
private val late = rx("""$DUE$""")
private fun String.tidy() = trim(' ', '(', ')', '•', '·', '|', '–', '—', '-', ',', '.', ':', '/', '&', '+', ';', '@')
private class HourRow(val time: Times, val weekdays: List<DayOfWeek>)
private class Row(val days: List<Day>, val hours: List<HourRow>, val name: String?, val place: String?, val longRun: Boolean, val announced: Boolean, val step: Boolean = false)

// Keep the text on both sides of a clock, since either side can name a session.
private fun row(source: String, mark: Mark? = null): Row {
    val text = paired.replace(source, "$1$3m$2$3m")
    val hours = mutableListOf<HourRow>()
    var from = 0
    var weekdays = emptyList<DayOfWeek>()
    val rest = clocks.replace(text) { m ->
        val lead = text.substring(maxOf(from, m.range.first - 64), m.range.first)
        if (nonClock.containsMatchIn(lead)) return@replace m.value
        val time = findTimes(m.value) ?: return@replace m.value
        // Noon or midnight in a heading is often part of its name.
        if (m.value.first().isLetter() && time.second == null && (mark == null || lead.tidy().isNotEmpty()) &&
            text.tidy() != m.value && !filler.matches(lead.tidy()) && !noonSession.containsMatchIn(text)) return@replace m.value
        from = m.range.last + 1
        val tail = text.substring(from, minOf(from + 26, text.length))
        // A weekday before the doors time also governs the start on that line.
        val context = if (tail.startsWith(" on ", true)) lead + tail else lead
        weekdays = weekday.findAll(context).map { week(it.value) }.toList().ifEmpty { weekdays }
        if (access.containsMatchIn(lead) || finish.containsMatchIn(tail) && !clocks.containsMatchIn(tail)) return@replace " "
        if (stop.containsMatchIn(lead) && hours.isNotEmpty()) {
            val h = hours.last()
            hours[hours.lastIndex] = HourRow(h.time.first to time.first, h.weekdays)
        } else if (!stop.containsMatchIn(lead)) hours.add(HourRow(time, weekdays))
        " | "
    }
    val timed = hours.isNotEmpty() // A period after a clock can introduce a meeting point.
    val clean = if (timed) cueWords.replace(weekday.replace(rest.replace("| . ", "| "), ""), "").replace("@  |", "|").replace("@ |", "|") else rest
    val located = if (collective.containsMatchIn(clean)) collective.replaceFirst(clean, "Venue: ") else if (timed || mark != null)
        atPlace.replace(clean) { m ->
            val tail = clean.substring(m.range.last + 1, minOf(m.range.last + 101, clean.length)).substringBefore('|')
            if (m.value == "(" || clean.take(m.range.first).lastOrNull { it != ' ' } in listOf(null, '|', '•') ||
                venue.containsMatchIn(tail) || rooms.containsMatchIn(tail) || address.containsMatchIn(tail)) "@" else m.value
        } else clean
    val words = (if (!timed && mark == null && compound.containsMatchIn(located)) listOf(located) else located.split(split)).map { edges.replace(it.tidy(), "").tidy() }
        .filter { it.any(Char::isLetter) && !filler.matches(it) && !marginal(it) && !absent(it) &&
            !clockLabel.matches(it) && !accessLine.matches(weekday.replace(it, "").trim()) }
    val explicit = label.find(located)?.let { located.drop(it.range.last + 1) } ?: located.substringAfter('@', "")
    val place = placeText(explicit.tidy())?.takeUnless { marginal(it) || marginal(clean.substringBefore('@')) } ?: words.lastOrNull {
        val building = (words.size > 1 || !timed && mark == null) && (rooms.containsMatchIn(it) || address.containsMatchIn(it) || locality.matches(it)) ||
            venue.containsMatchIn(it) && (words.size > 1 || venue.findAll(it).any { m -> m.range.last == it.lastIndex } || ',' in it || it.last().isDigit())
        (building || direction.containsMatchIn(rest)) && !notice.containsMatchIn(it)
    }
    val name = words.firstOrNull { it != place && !skip.containsMatchIn(it) && !label.containsMatchIn(it) }?.let(::titleText)
    return Row(mark?.days.orEmpty(), hours, name, place?.removePrefix("in "), mark?.longRun == true, collective.containsMatchIn(clean), timed && steps.containsMatchIn(text))
}

private fun rows(answer: String, today: LocalDate, order: Boolean, strict: Boolean = true): List<Row> = buildList {
    val heading = monthHeading.findAll(answer).singleOrNull()
    var ignore = false
    var officeHours = false
    for (raw in answer.lineSequence().flatMap { it.splitToSequence(";", " / ") }) {
        val line = bullet.replace(blanks.replace(raw.trim(), " "), "")
        if (line.isEmpty() || skip.containsMatchIn(line) || distance.containsMatchIn(line)) continue
        val s = military.replace(shortDots.replace(line, "$1$4 $2 $3$4"), "$1 $2:$3")
        val cut = other.find(s)
        val part = if (ignore) "" else s.take(cut?.range?.first ?: s.length).trim()
            .let { if (cut != null && clocks.containsMatchIn(it) && clocks.replace(it, "").none(Char::isLetterOrDigit)) "" else it }
        ignore = cut != null && s.none(Char::isDigit) || accessLine.matches(s.tidy())
        if (office.containsMatchIn(s)) officeHours = true
        if (part.isEmpty()) continue
        val value = if (label.containsMatchIn(part)) part else field.replace(sentence.replace(part, ""), "").trim()
        val dates = marks(value, today, order, heading)
        if (dates.isNotEmpty()) officeHours = false
        else if (!officeHours) add(row(value))
        for ((i, d) in dates.withIndex()) {
            if (strict && late.containsMatchIn(value.take(d.start))) break
            val prefix = if (i == 0) value.take(d.start) else ""
            add(row(prefix + " | " + value.substring(d.end, dates.getOrNull(i + 1)?.start ?: value.length), d))
        }
    }
}

// Look for the same layout at every date (or hour) before borrowing a name from above.
private fun groups(rows: List<Row>, indices: List<Int>): List<List<Row>> {
    if (indices.size < 2) return listOf(rows)
    val tail = rows.drop(indices.last() + 1)
    val above = tail.none { it.name != null } && tail.count { it.place != null } < 2 && indices.all { i ->
        rows[i].name == null && rows.getOrNull(i - 1)?.let { it.name != null && it.hours.isEmpty() && it.days.isEmpty() } == true
    }
    return (indices.map { if (above) it - 1 else it } + rows.size).zipWithNext(rows::subList)
}

private const val hhmm = """([01]\d|2[0-3])([0-5]\d)"""
private val compact = rx("""^(?!(?:19|20)\d\d ?$TO ?(?:19|20)\d\d)$hhmm ?($TO) ?$hhmm\b""")
private val daypart = rx("""^(?:morning|afternoon|evening) (?:class(?:es)?|workshops?|sessions?|programmes?|talks?)$""")
private val connector = rx(""" (?:in|of|for|at|by|to|and|the|on|from|with|into|through|around|about|under)$""")
private fun titleCase(s: String) = s.split(' ').all { it.firstOrNull()?.isUpperCase() == true && it.any(Char::isLowerCase) }
private fun repair(answer: String): String {
    val text = preamble.replaceFirst(answer.replace("**", "").trimStart(), "")
    val lines = text.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
    val result = mutableListOf<String>()
    val runs = mutableMapOf<Set<String>, Int>()
    for ((i, raw) in lines.withIndex()) {
        // A second reading can swap lines or end after just the masthead.
        val run = lines.subList(i, minOf(i + 3, lines.size))
        if (run.size == 3 && i - runs.getOrPut(run.toSet()) { i } >= 3) break
        if (run.size == 2 && (raw to run.last()) in lines.take(i).zipWithNext()) break
        if (run.size == 1 && i >= 3 && raw == lines.first()) break
        // Restore a pair of compact clocks, except for possible year ranges.
        val line = compact.replaceFirst(raw, "$1:$2$3$4:$5")
        val prev = result.lastOrNull().orEmpty()
        val open = connector.containsMatchIn(prev) && (prev.any(Char::isLowerCase) || line.none(Char::isLowerCase))
        // An earlier heading or parallel bullet can confirm a capitalised continuation.
        val prefix = prev.substringAfterLast(", ", "")
        val addressWrap = prefix.isNotEmpty() && result.any { it.equals("$prefix $line", true) }
        val item = prev.substringAfterLast('•', "").trim()
        val bulletWrap = item.isNotEmpty() && ' ' !in item && result.any { '•' in it && it.endsWith(" $line", true) }
        // A bare time under a named activity closes that part of the day.
        val slot = result.size >= 2 && daypart.matches(result[result.lastIndex - 1]) && clocks.matches(line)
        // Matching title case between a capitalised masthead and the first stop marks one heading.
        val heading = i == 2 && lines.first().all { it.isUpperCase() || it == ' ' } && titleCase(prev) && titleCase(line) &&
            lines.getOrNull(i + 1)?.substringBefore(' ')?.all(Char::isUpperCase) == true && !venue.containsMatchIn("$prev $line")
        val wrap = heading || addressWrap || bulletWrap || line.first().isLowerCase() || open || prev.lastOrNull() in listOf(':', ',', '&')
        val continuation = wrap && prev.isNotEmpty() && line.first().isLetter() && !aside.containsMatchIn(line) &&
            !marginal(prev) && !credit.containsMatchIn(line) && !field.containsMatchIn(prev) &&
            !clocks.containsMatchIn(line) && !weekday.containsMatchIn(line)
        if (slot || continuation) result[result.lastIndex] = "$prev $line"
        else result.add(line)
    }
    return result.joinToString("\n")
}

// The days of a flyer that names no date: "This Saturday • 11am", "This Fri–Sun", or "Wednesday at 10.30am" under "this week".
private val thisDay = rx("""\bthis ($WEEK)(?: ?$TO ?($WEEK))?""")
private val lineDay = rx("""(?m)^[*\t ]{0,4}($WEEK)(?=[ ,•@:–-]{1,4}(?:at |from )?(?:\d|noon|midday))""")
private val thisWeek = rx("""\bthis week\b""")
private val always = rx("""\b(?:every|weekly|closed|opening hours)\b""")
private fun dated(text: String, today: LocalDate): String {
    if (calendar.containsMatchIn(text) || always.containsMatchIn(text)) return text
    val days = mutableSetOf<LocalDate>()
    fun next(s: String) = today.plusDays((week(s).value - today.dayOfWeek.value + 7L) % 7).also(days::add)
    val said = thisDay.replace(text) { m -> m.groupValues.drop(1).filter(String::isNotEmpty).joinToString(" – ") { next(it).toString() } }
    val all = if (thisWeek.containsMatchIn(text)) lineDay.replace(said) { next(it.groupValues[1]).toString() } else said
    return if (days.size > 1) all else text
}

fun readEvents(said: String, today: LocalDate, monthFirst: Boolean = true): List<Event> {
    val answer = dated(hoursInWords(said), today)
    val text = repair(answer)
    val single = readEvent(answer, today, monthFirst) // Keep the original date gate and single answer.
    val date = single.date ?: return emptyList()
    val one = if (text == answer) single else readEvent(text, today, monthFirst)
    val rows = rows(text, today, monthFirst).takeIf { all -> all.any { it.days.isNotEmpty() } } ?: rows(text, today, monthFirst, strict = false)
    val dated = rows.indices.filter { rows[it].days.isNotEmpty() }
    val blocks = groups(rows, dated)
    val hosts = presenter.findAll(text).map { it.groupValues[1].trim() }.toSet()
    val venues = rows.mapNotNull { it.place }.distinct().filter { (it != one.title || locality.matches(it)) && it !in hosts }
    // A day caption above several named hours also covers a day with just one.
    val acts = blocks.map { block -> block.filter { it.hours.isNotEmpty() }.mapNotNull { it.name } }
    val titles = if (acts.all { it.isNotEmpty() } && acts.any { it.size > 1 }) acts.map { it.first() } else blocks.map { block ->
        block.firstNotNullOfOrNull { it.name } ?: block.mapNotNull { it.place }.takeIf { it.size > 1 }?.first()
    }
    // A tour stop repeated after the comma identifies the town, not the act.
    val stops = blocks.indices.all { i -> blocks[i].any { it.place?.substringAfterLast(", ", "")?.equals(titles[i], true) == true } }
    val named = !stops && titles.none { it == null } && titles.distinct().size > 1
    if (!named && rows.any { it.longRun }) return listOf(single)
    val shared = rows.filter { it.hours.isNotEmpty() }.singleOrNull()?.takeIf { !named || it.days.isEmpty() }?.hours.orEmpty()
    val announced = rows.firstOrNull { it.announced }?.place
    val common = announced ?: venues.filter(locality::matches).singleOrNull() ?: venues.filterNot(institution::containsMatchIn).singleOrNull() ?: venues.singleOrNull()
        ?: one.place?.takeUnless { marginal(it) || it in hosts || named && it in titles || acts.any { names -> it in names } }
        ?: rows.lastOrNull()?.takeIf { named && it.hours.isEmpty() && it.days.isEmpty() && it.name !in titles }?.name
    val before = rows.take(dated.firstOrNull() ?: 0)
    // Activity wording can make the name of a building part of the title.
    val activityLine = before.lastOrNull()?.let { it.name ?: it.place }?.takeIf { activity.containsMatchIn(it) && it != common }
    val heading = activityLine ?: one.title?.takeUnless { collective.containsMatchIn(it) || description.containsMatchIn(it) }
        ?: before.lastOrNull { it.name != null && !description.containsMatchIn(it.name) }?.name ?: one.title
    val events = mutableListOf<Event>()
    programme@ for ((i, block) in blocks.withIndex()) {
        val days = block.flatMap { it.days }.ifEmpty { listOf(Day(date, one.weekday)) }
        // Parallel routes can share a printed start but have different meeting points.
        if (blocks.size == 1 && days.size == 1 && shared.size == 1 && together.containsMatchIn(text)) {
            val (start, end) = shared.single().time
            val routes = block.zipWithNext().filter { (n, p) -> n.name != null && n.days.isEmpty() && n.hours.isEmpty() && p.place != null && p.name == null }
                .map { (n, p) -> Event(n.name, days.single().date, start, end, p.place, days.single().odd) }.distinct()
            if (routes.size > 1 && routes.map { it.place }.distinct().size == routes.size) return routes.take(12)
        }
        val times = block.indices.filter { block[it].hours.isNotEmpty() }
        val sessions = groups(block, times)
        val names = sessions.map { session -> session.firstNotNullOfOrNull { it.name } }
        val separate = names.none { it == null } && names.distinct().size > 1
        // On one day, hours of which at most one names an item of its own are the steps of one event.
        if (blocks.size == 1 && days.size == 1 && separate && times.count { !block[it].step } < 2) return listOf(single)
        // Mixed cues among bare hours can mark a prelude to the main act.
        if (blocks.size == 1 && days.size == 1 && times.size > 1 && !separate &&
            times.any { block[it].name != null } && times.any { block[it].name == null }) return listOf(single)
        if (blocks.size == 1 && days.size == 1 && separate && names.all { ' ' !in it.orEmpty() } &&
            names.any { one.title?.endsWith(" $it", true) == true }) return listOf(single)
        val title = if (named) titles[i] else heading ?: rows.firstNotNullOfOrNull { it.name }
        val place = if (blocks.size == 1) common else block.firstNotNullOfOrNull { r -> r.place?.takeUnless { it == title } } ?: common
        // Repeated room headings above named slots apply until the next room.
        val heads = times.map { block.getOrNull(it - 1)?.takeIf { row -> row.hours.isEmpty() }?.place }
        val sections = heads.firstOrNull() != null && heads.filterNotNull().distinct().size > 1 &&
            times.all { block[it].name != null && block[it].place == null } && sessions.last().none { it.place != null }
        val local = sessions.map { it.firstNotNullOfOrNull { row -> row.place } }
        val repeated = local.count { it != null } > 1
        val aligned = sessions.count { it.getOrNull(1)?.place != null } > 1 && sessions.all { it.first().name != null && it.getOrNull(1)?.hours?.isEmpty() == true }
        for (d in days) for ((k, session) in sessions.withIndex()) {
            val hours = session.flatMap { it.hours }.ifEmpty { shared }
            val matches = hours.filter { it.weekdays.isEmpty() || d.date.dayOfWeek in it.weekdays }
            if (matches.isEmpty() && hours.isNotEmpty()) continue
            for (h in matches.map { it.time }.ifEmpty { listOf(null) }) {
                val room = if (sections) heads.take(k + 1).lastOrNull { it != null }
                    else local[k]?.takeIf { repeated || separate && session.first().place != null }
                        ?: session.getOrNull(1)?.name?.takeIf { aligned && it.startsWith("The ", true) }
                val entry = Event(if (separate) names[k] else title, d.date, h?.first, h?.second, room ?: place, d.odd)
                // The model often repeats the same slot as a sentence with slightly different wording.
                val parallel = separate && session.any { it.name != null && it.hours.isNotEmpty() }
                if (events.none { it.date == d.date && it.start == entry.start && (!parallel || it.title == entry.title) }) events.add(entry)
                if (events.size == 12) return events
                if (block.any { it.longRun }) continue@programme // Only the opening day belongs in the list.
            }
        }
    }
    // The same event once more, only without its hour.
    events.removeAll { e -> e.start == null && events.any { it.start != null && it.date == e.date && it.title.equals(e.title, true) } }
    return if (events.size > 1) events else listOf(single)
}
