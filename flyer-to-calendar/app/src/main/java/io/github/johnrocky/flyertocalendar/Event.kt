package io.github.johnrocky.flyertocalendar

import java.time.*

data class Event(
    val title: String? = null, val date: LocalDate? = null,
    val start: LocalTime? = null, val end: LocalTime? = null,
    val place: String? = null, val weekday: DayOfWeek? = null,
) { val empty get() = date == null }

internal fun rx(s: String) = Regex(s, RegexOption.IGNORE_CASE)
internal val blanks = rx("""[\s\p{Zs}]{1,64}""")
internal val field = rx("""^(title|event|name|date|day|time|place|location|venue|where)(?: of the event)? ?:""")
private val dateField = rx("""^(?:date|day)(?: of the event)? ?: ?(?=.*\d)""")
internal val sentence = rx("""^(?:The|Its) (title|event|name|date|time|place|location|venue)(?: of the event)? is(?: titled| called| on| at)? """)
private val opening = rx("""\b(?:here|poster|flyer|image|following|extracted|information|requested)\b""")
private val retold = rx("""^(?:The|This) (?:event|poster|flyer)\b.{0,40}\b(?:is|announces|advertises) """)
private val nothing = rx("""^(?:not (?:specified|given|shown|stated|listed|provided|available|mentioned|visible)|none|n/?a|unknown|unspecified|null|insert|no (?:specific )?(?:time|date|place|location|venue|title))\b""")
private val intro = rx("""^(?:join us for |(?:the )?event (?:title|name)(?: is |: ?))""")
private val continuation = rx("""(?: (?:with|of|and|&)|\p{L}:)$""") // A trailing connector suggests a wrapped title.
private val unfinished = rx("""^(?!.*\b(?:join|invite[sd]?|welcome|come|see|meet|visit)\b).* (?:the|an?|in|on|for|from|over|under|at|by|to|into|through|around)$""")
private val stub = rx("""^(?:\d{1,3} ?(?:k|km|miles?)|(?:19|20)\d\d)$""") // "Harbour Run" and "10K" on two lines
private val openEnd = rx("""\b(?:finish(?:es)?|ends?|until|till) ?:?$""")
private val presents = rx("""^(?:proudly )?presents?\b.{0,3}$""")
private fun wrapped(lines: List<String>): List<String> = buildList {
    for (s in lines) {
        val p = lastOrNull().orEmpty()
        val town = p.endsWith(',') && s.length < 32 && titled(s) && s.none(Char::isDigit) && !weekday.containsMatchIn(p + s) && !calendar.containsMatchIn(p) && !clocks.containsMatchIn(p) && !label.containsMatchIn(s)
        val hour = openEnd.containsMatchIn(p) && clocks.containsMatchIn(p) && clocks.find(s)?.range?.first == 0
        if (town || hour) set(lastIndex, "$p $s") else add(s)
    }
}
private val activity = rx("""\b(?:walk|run|tour|meet|sale|show|fair|concert|parade|workshop|festival|night|party|f[eê]te|gala|picnic|dance|dinner|supper|breakfast|brunch|lunch|clean-?up|reunion|bazaar|auction|tournament|race|derby|carnival|ceremony|service|recital|social|quiz|lecture|talk|class|day)$""")
internal val aside = rx("""^(?:by |park(?:ing)? (?:at|in|on|behind) |(?:photograph[sy]?|paintings?|drawings?|prints?|sculptures?|works?|music|words|poems|written|directed|curated) by |supported by |in aid of |performed in |for (?:children|kids|ages) |(?:plus|[+]) (?:special )?guests|opening night$|save the dates?$|(?:free )?(?:entry|admission|tickets?|bookings?|rsvp)\b|all welcome|please |note:|register |https?://|www\.|u\d[\du &/–,-]{0,16}$|\d{1,4}[.,\d]{0,4} (?:miles?|km)$)|\b(?:pt[ao]|association|society|sponsors?|invites? you(?: to)?|presents?)$|\b(?:association|federation|society) of [\p{L} ]{2,30}$""")
private val venueLine = rx("""\b(?:hall|cent(?:er|re)|auditorium|theat(?:re|er)|church|clubhouse)$|^[\p{L}’'&. -]{1,36} [\p{L}’'&.-]{2,24}, [\p{L} -]{2,28}$""")
private val noName = rx("""\p{Sc}|^\d{1,10} |\bages? \d|\b(?:presents?|presented by|sponsored by|directed by|admission|tickets?)\b""")
internal val venue = rx("""\b(?:theat(?:re|er)|cinema|[a-z]{0,15}kino|fairgrounds?|showgrounds?|cathedral|chapel|temple|pavilion|auditorium|halle?|cent(?:re|er)|library|school|church|museum|gallery|park|garden|gardens(?=,)|rooms?|pool|bhavan|[a-z]{0,15}bibliothek|stadium|arena|club|caf[ée]|house|^road|^st|square)\b""")
internal const val WEEK = """\b(?:mon|tues?|wed(?:s|nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:days?)?\b"""
private val caption = rx("""^(?:with |live (?:in|at) |ages? |in conversation |school holiday |half.term at )|\b(?:round \d|bank holiday $WEEK|league$|duet$|(?:walk|tour|plays?) in English|(?:players|company|committee)$)""")
private val description = rx("""^an? .{0,35}\b(?:talk|film|play|reading|class|show|tour)\b|^(?-i:An? \p{Ll})""")
internal val notice = rx("""\p{Sc}|\b\d{6}\b|\d[\d ()+.-]{7,18}\d|https?://|\w[.][a-z]{2,12}\b|\b(?:tickets?|bookings?|register|bring|admission|prices?(?=[: ]{1,2}\d)|""" +
    """age[sd]?|provided|welcome|proceeds|sponsored|to follow|entry|supplied|network|fees?|cost|registration required|sign up|adults only|reserved|contact|donations?|e-?mailed)\b|^(?:book (?:now|online|at|on|by|via|your)\b|call |free |wear |please |for |use |enter )""")
internal val label = rx("""(?:^|[•|] ?)(?:(?:meeting point|start(?:ing)? point|meet|start(?: and finish)?|venue|location|place|where) ?: ?|(?:meet|live) at |@ ?)""")
internal val direction = rx("""^(?:meet (?:outside|by|under|near|inside|in front of|at)|start(?:s|ing)?(?: and finish(?:es)?)? (?:at|from)|at|from) """)
private val divider = rx(""" ?[•|·] ?| [–—/] """)
private val link = rx("""(?:^| )@ ?| (?:at|from) """)
private val street = rx("""\b(?:street|avenue|ave|rd|lane|court|drive|dr|rue)\b| (?:st|road)\b""")
private val host = rx("""^st\b|\b(?:club|school|church)\b""")
private val versus = rx("""\p{L} vs?\.? \p{L}""")
private val feast = rx("""\b(?:day|eve|week|month|season)$""") // "Easter Day • 28 March" names the day.
private val campaign = rx("""^[^\d,]{1,60}\bdrive$""") // A food drive, not Mill Drive 4.
private val proper = Regex("""^(?:[\p{Lu}\d&/]|l[’']|(?:de|des|du|la|the|at|of|am|im|der|le|on|in|and|et|und|v|vs|by|for|with|from|to|or|an?)\b)""")
private val pending = rx("""^(?:tba|tbd|to be (?:announced|confirmed|decided)|not (?:applicable|explicitly|included|indicated|present|clear|in the)|there is no|no event)\b""")
private fun missing(s: String) = s.dropWhile { !it.isLetterOrDigit() }.let { it.isEmpty() || nothing.containsMatchIn(it) }
internal fun absent(s: String) = missing(s) || pending.containsMatchIn(s.trimStart('(', '[', '"'))
private fun plausible(s: String) = s.length in 2..100 && s.any(Char::isLetter) && !absent(s) && !notice.containsMatchIn(s)
private fun titled(s: String) = s.split(' ').all { proper.containsMatchIn(it) }
private fun placeRank(s: String): Int = s.split(divider, 4).maxOf(::rank)
private fun rank(s: String): Int = when {
    !plausible(s) -> 0
    street.containsMatchIn(s) && (s.first().isDigit() || s.startsWith("No.", true)) -> 1
    venue.containsMatchIn(s) && ',' in s -> 7
    venue.containsMatchIn(host.replace(s, "")) && titled(s) -> 6
    ',' in s && titled(s) -> 5
    venue.containsMatchIn(s) && titled(s) -> 4 // "American Club of Lyon" may be the host.
    venue.containsMatchIn(s) -> 3 // "No bikes in the auditorium"
    direction.containsMatchIn(s) || titled(s) -> 2
    else -> if (street.containsMatchIn(s)) 1 else 0
}
private val quoted = rx("""^["“]([^"”]{2,100}?),?["”],? """)
internal fun titleText(s: String) = intro.replace(quoted.find(s)?.groupValues?.get(1) ?: s.substringBefore(" @ "), "").trim().removeSuffix(".").trim('"', '“', '”').takeUnless(::absent)
internal fun placeText(s: String) = direction.replace(s.split(divider, 4).let { parts -> parts.maxByOrNull(::placeRank)?.takeIf { placeRank(it) > 2 } ?: parts.first() }.trim(), "")
    .takeIf { it.any(Char::isLetter) && !absent(it) && findTimes(it.trimEnd('!', '.', '?')) == null }

/** "3 to 5 in the afternoon" is 3 to 5 pm. */
internal fun hoursInWords(s: String) = inWords.replace(spelt.replace(s) { m ->
    val hour = NUMBERS.indexOf(m.groupValues[2].lowercase()) + 1
    when (m.groupValues[1].lowercase().trim()) { "half", "half past" -> "$hour:30"; "quarter past" -> "$hour:15"; "quarter to" -> "${if (hour == 1) 12 else hour - 1}:45"; else -> "$hour" }
}) { "${it.groupValues[1]} ${if (it.groupValues[2].equals("morning", true)) "am" else "pm"}" }
private val NUMBERS = listOf("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
// "Half seven in the evening", as it is said in Britain and Ireland: half past seven.
private val spelt = rx("""\b((?:half(?: past)?|quarter (?:past|to)) )?(${NUMBERS.joinToString("|")})(?= (?:o'clock )?in the (?:morning|afternoon|evening)\b| ?[ap]\.?m\b)""")
private val inWords = rx("""(?<![\d./])(\d{1,2}(?:[:.]\d\d)?) (?:o'clock )?in the (morning|afternoon|evening)\b""")

fun readEvent(answer: String, today: LocalDate, monthFirst: Boolean = true): Event {
    val lines = hoursInWords(answer).lineSequence().map {
        blanks.replace(it.replace("**", "").trim(), " ").removePrefix("- ").removePrefix("* ").trim()
    }.filter { it.isNotEmpty() }.distinct().toList().let { if (it.size > 1 && it.first().endsWith(":") && opening.containsMatchIn(it.first())) it.drop(1) else it }
        // Below the lines of the flyer the model at times tells the same again.
        .let { all -> all.filterNot { retold.containsMatchIn(it) || sentence.containsMatchIn(it) }.takeIf { it.size > 2 && it.any { s -> findDate(s, today, monthFirst) != null } } ?: all }
        .let(::wrapped)
    val named = mutableMapOf<String, String>()
    for (line in lines) {
        val m = field.find(line) ?: sentence.find(line) ?: continue
        val key = when (val k = m.groupValues[1].lowercase()) {
            "event", "name" -> "title"; "day" -> "date"; "where", "venue", "location" -> "place"; else -> k
        }
        val value = line.drop(m.value.length).trim().let { if (key != "date" && m.value.endsWith(' ')) it.removeSuffix(".") else it }
        if (key !in named && value.isNotEmpty()) named[key] = value
    }
    fun known(key: String) = named[key]?.takeUnless(::missing)
    if ("title" !in named && lines.size > 3 && lines.count(field::containsMatchIn) < lines.size / 2) lines.indexOfFirst { dateField.containsMatchIn(it) }.let { i ->
        if (i >= 0) return readEvent(lines.mapIndexed { k, s -> if (k == i) dateField.replace(s, "") else s }.joinToString("\n"), today, monthFirst)
    }
    fun day(s: String) = findDate(s, today, monthFirst)
    val source = if ("date" in named) listOfNotNull(known("date")) else lines
    val days = source.map(::day).toMutableList()
    if (days.all { it == null }) inferDay(source, today)?.let { (i, d) -> days[i] = d }
    val at = days.indices.firstOrNull { days[it] != null && !due.containsMatchIn(source[it]) } ?: days.indexOfFirst { it != null }
    val d = days.getOrNull(at)
    if ("title" in named || "date" in named) {
        val t = known("time")?.let(::findTimes) ?: choose(lines.flatMap { slots(it, day(it) != null, false) })
        val heading = if ("title" in named) known("title") else lines.firstOrNull(intro::containsMatchIn)
        return Event(heading?.let(::titleText), d?.date, t?.first, t?.second, known("place")?.let(::placeText), d?.odd)
    }
    if (d == null) return Event()
    val am = lines.any(morning::containsMatchIn)
    val pm = lines.any(evening::containsMatchIn)
    val hours = lines.mapIndexed { i, s ->
        val prior = lines.getOrNull(i - 1)?.takeIf(prep::matches)
        slots(if (prior == null) s else "$prior $s", days[i] != null, s.startsWith("Time:", true), am, pm)
    }
    val t = choose((hours.drop(at) + hours.take(at)).flatten())
    if (lines.size == 1) return Event(null, d.date, t?.first, t?.second, null, d.odd)
    val words = mutableListOf<Int>()
    val places = mutableListOf<String>() // Keep the printed order for ties.
    var spare: Int? = null // A description can be the only heading.
    var explicit: String? = null
    for ((i, s) in lines.withIndex()) {
        val timed = hours[i].isNotEmpty()
        val cut = label.find(s) ?: link.findAll(s).lastOrNull { '@' in it.value || timed || days[i] != null && it.value == " at " && day(s.drop(it.range.last + 1)) == null }
        if (explicit == null && cut != null && !notice.containsMatchIn(calendar.replace(s.take(cut.range.first), "")))
            explicit = placeText(s.drop(cut.range.last + 1))?.takeIf(::plausible)
        if (field.containsMatchIn(s) || sentence.containsMatchIn(s) || cut?.range?.first == 0 || i < at && explicit != null && cut == null && words.isNotEmpty()) continue
        when {
            // A divider can put the venue on either side of the hour.
            days[i] != null || timed && !s.endsWith(" at noon", true) -> if (cut == null && divider.containsMatchIn(s))
                for (p in s.split(divider, 4)) if ((venue.containsMatchIn(p) || timed && days[i] == null || placeRank(p) == 5 && !weekday.containsMatchIn(p)) && day(p) == null) placeText(p)?.let(places::add)
            prep.matches(s) || !dayWords.replace(s, "").any(Char::isLetter) || absent(s) || aside.containsMatchIn(s) || lines.getOrNull(i + 1)?.let(presents::matches) == true -> continue
            caption.containsMatchIn(s) || description.containsMatchIn(s) -> if (i < at && spare == null) spare = i
            direction.containsMatchIn(s) && (i > at || venue.containsMatchIn(s) || words.isNotEmpty() && !titled(s)) -> places.add(s)
            venueLine.containsMatchIn(s) && cut == null && !s.contains(" at ", true) && !s.contains(" of the ", true) -> places.add(s)
            i + 1 < at && words.isNotEmpty() && !activity.containsMatchIn(s) && !campaign.containsMatchIn(s) && lines[i + 1].any(Char::isDigit) && street.containsMatchIn(lines[i + 1]) -> places.add(s)
            else -> {
                words.add(i)
                if (i > at || venue.containsMatchIn(s) && !s.contains(" at ", true)) places.add(s.substringBefore(" / "))
            }
        }
    }
    fun name(s: String) = !noName.containsMatchIn(s) && (activity.containsMatchIn(s) || campaign.containsMatchIn(s) || !venue.containsMatchIn(s) && !street.containsMatchIn(s))
    // "Bike Clinic @ The Old Depot" names the event. A line in Title Case is a likelier name than a slogan.
    val clinic = lines.indices.firstOrNull { days[it] == null && hours[it].isEmpty() && " @ " in lines[it] && lines[it].substringBefore(" @ ").let { s -> ' ' in s && name(s) } }
    fun likely(i: Int) = i < at && name(lines[i]) && titled(lines[i]) && !lines[i].endsWith('!')
    val pick = clinic ?: words.firstOrNull { versus.containsMatchIn(lines[it]) && titled(lines[it]) && ',' !in lines[it] } ?: words.lastOrNull { likely(it) && ',' !in lines[it] } ?: words.lastOrNull(::likely)
    // "July 4th • Dog Parade"
    val beside = if (pick != null || lines[at].none(Char::isLetter)) null else lines[at].split(divider, 4)
        .firstOrNull { ' ' in it && titled(it) && name(it) && !feast.containsMatchIn(it) && ',' !in it && it.none(Char::isDigit) && !weekday.containsMatchIn(it) && findTimes(it) == null }
    // "Accordion Dance in the Market Hall" is the title if the place stands below the date.
    val above = if (pick != null || beside != null) null
        else lines.indices.lastOrNull { it < at && lines[it] in places && (spare == null && words.none { w -> w < at } || ',' !in lines[it] && titled(lines[it])) }
            ?.takeIf { i -> explicit?.let { it !in lines[i] } == true || places.any { p -> lines.indexOf(p) > at && placeRank(p) > 4 } }
    // Nothing above the date names the event, or only "A little mystery for the holidays": a name right below the date does.
    val bare = words.all { it > at || placeRank(lines[it]) > 4 }
    val below = if (pick != null || beside != null || above != null) null
        else words.firstOrNull { it > at && it <= (if (bare) at + 2 else at + 1) && ' ' in lines[it] && titled(lines[it]) && name(lines[it]) && ',' !in lines[it] && lines[it].none(Char::isDigit) }
            ?.takeIf { i -> explicit != null || (places + words.map(lines::get)).any { it != lines[i] && placeRank(it) > 4 } }
    val line = pick ?: above ?: below ?: if (beside != null) null else words.lastOrNull { it < at && name(lines[it]) } ?: words.lastOrNull { it < at } ?: spare ?: words.firstOrNull { !noName.containsMatchIn(lines[it]) }
    val prior = line?.let { lines.getOrNull(it - 1) }?.takeIf { p -> !field.containsMatchIn(p) && !aside.containsMatchIn(p) && days[line - 1] == null && hours[line - 1].isEmpty() && (continuation.containsMatchIn(p) || titled(p) && (stub.matches(lines[line]) || unfinished.matches(p) && p.any(Char::isLowerCase) == lines[line].any(Char::isLowerCase))) }
    val title = lines.firstOrNull { it.length > 4 && it.first() in "\"“" && it.last() in "\"”" } ?: beside ?: line?.let { if (prior == null) lines[it] else "$prior ${lines[it]}" }
    val place = if ("place" in named) known("place") else explicit?.takeIf { it.any(Char::isUpperCase) || places.none { p -> placeRank(p) > 4 } } ?: (places + words.filter { it < at && (placeRank(lines[it]) > 4 || lines[it].first().isDigit() && ',' in lines[it] && placeRank(lines[it]) == 1) }.map(lines::get)).filter { title?.startsWith(it) != true }.let { all ->
        val best = all.maxByOrNull(::placeRank)?.takeIf { placeRank(it) > 0 }
        // A house number and a town tell more than a bare name, unless that name stands right above them.
        val address = all.firstOrNull { it.first().isDigit() && ',' in it && placeRank(it) == 1 }
        if (best != null && address != null && placeRank(best) == 2 && lines.indexOf(address) != lines.indexOf(best) + 1) address else best
    }
    if (place == null) title?.split(" at ")?.takeIf { it.size == 2 }?.takeIf { (_, p) -> p.isNotEmpty() && p.first().isUpperCase() && !p.startsWith("The ") && titled(p) && (',' in p || venue.containsMatchIn(p)) }
        ?.let { (name, p) -> return Event(titleText(name), d.date, t?.first, t?.second, placeText(p), d.odd) }
    return Event(title?.let(::titleText), d.date, t?.first, t?.second, place?.let(::placeText), d.odd)
}

internal class Day(val date: LocalDate, val odd: DayOfWeek?)
internal val weekday = rx(WEEK)
private val dayWords = rx("""$WEEK|\b(?:and|to|at|on|only|every|eve|evenings?|nights?|mornings?|afternoons?|matinees?)\b""")
internal const val MONTH = """(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"""
internal const val TO = """(?:[-–—]|to|until|till|bis)"""
internal const val ORD = """(?:st|nd|rd|th|\.)?"""
private const val MORE = """(?: ?(?:$TO|&|and|\+) ?(?:$WEEK\.? )?\d{1,2}$ORD)?"""
internal const val DUE = """(?:\b(?:by|before|no later than|clos(?:e|es|ing)(?: date)?(?: on)?:?|(?:last day|deadline)\b[^\d\r\n]{0,28}?|(?:available|on sale)(?: from| on)?|""" +
    """(?:tickets|passes|bookings?|registration|entries|applications) (?:open |start )?(?:from|on)|""" +
    """(?:rain|cloud|snow|wind|storm|weather|alternat(?:e|ive)|back[- ]?up|make[- ]?up|reserve|spare) (?:date|day|back[- ]?up|make[- ]?up):?)|\p{Sc}\d[\d.,]{0,6} (?:through|until|till|if|before|by)) (?:$WEEK[., ]{1,3})?"""
internal const val YEAR = """,? ((?:19|20)\d\d)\b"""
// Exclude minutes, room numbers and prices before looking for the first date.
private val prices = rx("""\b(?:price|cost|tickets?|usd|eur|gbp)[ :]{1,3}\d{1,6}\.\d\d\b(?!\.\d)|\b\d{1,6}\.\d\d ?(?:each|usd|eur|gbp)\b""")
private val noise = rx("""(?:\p{Sc} ?|\broom[ :]{1,3})\d{1,8}(?:[.,]\d\d)?|\b\d{1,6}\.\d\d ?\p{Sc}""")
private fun clean(s: String) = noise.replace(prices.replace(s, "#"), "#")
private val before = rx("""(?<!\d[:./])\b(\d{1,2})$ORD(?:, ?\d{1,2}$ORD)?$MORE(?: of)? ?$MONTH(?![\p{L}\d])(?:$YEAR)?""")
private val after = rx("""\b$MONTH ?(\d{1,2})(?:st|nd|rd|th)?\b(?![:.]\d| ?[ap]\.? ?m\b)(?:$MORE$YEAR)?""")
internal val due = rx("""$DUE(?:\d{1,2}[\d./-]|\d{1,2}$ORD (?:of )?$MONTH|$MONTH ?\d)""")
internal val slash = rx("""(?<![\d/:.$])(?!24/7(?!/)|50/50)(\d{1,2})/(\d{1,2})(?:/((?:20)?\d\d))?(?![\d/]| ?(?:price|off|hours?|miles?|cups?|reviews?|sizes?)\b)""")
private val sizes = rx("""\bsizes?[ :]{1,3}$""")
internal val dotted = rx("""(?<![\d.])\b(\d{1,2})\.(?: ?$TO ?\d{1,2}\.)?(\d{1,2})\.((?:19|20)?\d\d)?(?!\w)""")
internal val iso = rx("""\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b""")
internal val dashed = rx("""(?<![\d-])\b(\d\d)-(\d\d)-((?:19|20)?\d\d)\b(?!-)""")
private val formats = listOf(before, after, slash, dotted, iso, dashed)
internal val calendar = rx(formats.joinToString("|") { it.pattern })
private val weekly = rx("""\b(?:every|each) ($WEEK)""")
private val hoursOnly = rx("""\b(?:opening hours|hours|open (?:from|until|at|\d)|closed|weekdays|weekends)\b""")
private val schedule = rx("""^(?:(?:this|tomorrow|tonight|today|every|each)[ •,:–-]{1,3})?$WEEK\.?(?: (?:morning|afternoon|evening|night))?(?:$|[, •@:-]{1,4}(?:at |from )?(?=\d{1,2}(?:\b|[aph])|noon|midday|midnight))""")
private val recurring = rx("""\b(?:every|daily|weekly|each|opening hours|hours|open (?:from|until|at|\d)|closed|weekdays|weekends)\b|days\b""")
internal fun week(s: String) = DayOfWeek.entries.first { s.startsWith(it.name.take(3), true) }
private fun inferDay(lines: List<String>, today: LocalDate): Pair<Int, Day>? {
    val again = lines.indexOfFirst(weekly::containsMatchIn) // "Every Friday": the next one.
    val i = lines.indexOfFirst(schedule::containsMatchIn).takeIf { it >= 0 } ?: again
    if (i < 0 || lines.any { (if (again < 0) recurring else hoursOnly).containsMatchIn(it) || calendar.containsMatchIn(it) }) return null
    val day = week((if (again < 0) weekday.find(lines[i])!!.value else weekly.find(lines[again])!!.groupValues[1]))
    if (lines.any { s -> weekday.findAll(s).any { week(it.value) != day } }) return null
    return i to Day(today.plusDays((day.value - today.dayOfWeek.value + 7L) % 7), null)
}

internal fun findDate(text: String, today: LocalDate, monthFirst: Boolean = true): Day? {
    if (text.none(Char::isDigit)) return null
    val s = clean(text)
    val (form, hit) = formats.mapNotNull { f -> f.find(s)?.let { f to it } }.minByOrNull { it.second.range.first } ?: return null
    val (a, b, c) = hit.destructured
    val printed = weekday.find(s)?.let { week(it.value) }
    fun number(name: String) = Month.entries.firstOrNull { it.name.startsWith(name.take(3).uppercase()) }?.value ?: 0
    fun date(m: Int, d: String, y: String = c): LocalDate? {
        val md = runCatching { MonthDay.of(m, d.toInt()) }.getOrNull() ?: return null
        if (y.isNotEmpty()) return (y.toInt() + if (y.length == 2) 2000 else 0).let { if (md.isValidYear(it)) md.atYear(it) else null }
        return (today.year..minOf(today.year + 8, Year.MAX_VALUE)).firstOrNull { md.isValidYear(it) && md.atYear(it) >= today }?.let(md::atYear)
    }
    // Slash and short dashed dates can switch order to agree with a weekday.
    val result = when (form) {
        before -> date(number(b), a)
        after -> date(number(a), b)
        iso -> date(b.toInt(), c, a)
        dotted -> if (!monthFirst) date(b.toInt(), a) else if (c.isNotEmpty()) date(a.toInt(), b) else null
        else -> {
            if (sizes.containsMatchIn(s.take(hit.range.first))) return null
            val options = listOfNotNull(date(a.toInt(), b), date(b.toInt(), a)).let { if (monthFirst) it else it.reversed() }
            options.firstOrNull { it.dayOfWeek == printed } ?: options.firstOrNull()
        }
    } ?: return null
    return Day(result, printed?.takeIf { it != result.dayOfWeek })
}

// Each endpoint captures a word, or an hour with optional minutes and meridiem.
private const val TOKEN = """\b(?:((?:12 ?)?(?:noon|midday|midnight))|(\d{1,2})([:.]\d\d| ?Uhr| ?hrs?| ?h(?: ?\d\d)?|\d\d ?hrs?)?( ?[ap]\.? ?m|[ap])?)\b"""
internal val clocks = rx("""(?<!\d[:./])$TOKEN(?:\.? ?($TO) ?$TOKEN)?""")
private val morning = rx("""\b(?:mornings?|breakfast|dawn|sunrise)\b""")
private val evening = rx("""\b(?:eve|evenings?|nights?|matin[ée]es?|till late|until late)\b""")
private val afternoon = rx("""\bafternoons?\b""")
private val stage = rx("""\b(?:show|curtain|doors|music|kick[- ]?off)\b""")
private val cue = rx("""(?:\b(?:at|from|show|curtain|starts?|doors|music|begins?|until|till|to) |@ ?)$""")
// What people come early for: the event itself starts later.
internal val prep = rx("""\b(?:doors?|gates?|turnstiles?|entry|entrance|(?<!free )admission|registration|(?:reception|welcome|help|information) desk|box office|sign[- ](?:up|in)|warm[- ]up|check[- ]?in|weigh[- ]in|names in|""" +
    """report(?:ing)?|(?:packet|bib|number) pick[- ]?up|preview|viewing|inspection|assembl[ey]|arrive|arrival|be seated|your (?:seats?|places?)|briefing|muster|line[- ]?up|gather|""" +
    """(?:collect|pick up) (?:your |the )?(?:race )?(?:chips?|bibs?|numbers?|packs?)|(?:stall|store) ?holders?|vendors?|exhibitors?|load[- ]in|set[- ]?up|bump[- ]in|sound ?check|roads? closed?|""" +
    """foyer|bar opens|shuttles?|parking|seating|(?:coffee|tea|refreshments)(?: and \p{L}{3,12})? (?:from|at|served))\b""")
internal val begin = rx("""\b(?:starts?|begins?|commences?|kick[- ]?off|throw[- ]in|tip[- ]?off|curtain|gun|(?:sets?|moves?|splash|push|step|blast)[- ]?off|launch(?:es)?|first (?:question|race|match|game|whistle|ball|lot|dance)|on stage)\b""")
internal val opens = rx("""\bopens?\b""")
internal val by = rx("""\bby (?:# ?)?$""")
private val stageCue = rx("""(?:\b(?:show|music|concert|film|performance|lecture|talk|play|screening|service|race|walk|parade)|${begin.pattern}|${prep.pattern}):?(?: at)? $""")
private val tailCue = rx("""^ ?[•–—:-]? ?(?:performance|show|concert|${begin.pattern}|${prep.pattern})""")
private val spoken = rx("""$WEEK at $""") // "Saturday at 2"
private val simple = rx("""^(?:# ?[•,]? ?|serving )?\d""")
private val inDay = rx("""^ (?:till late|in the (?:morning|afternoon|evening))\b""")
private val forStart = rx("""\bfor (?:a )?$""")

private class Hour(g: List<String>, i: Int) {
    val word = g[i]
    val hour = g[i + 1].toIntOrNull() ?: 12
    val detail = g[i + 2]
    val minutes = detail.filter(Char::isDigit).toIntOrNull() ?: 0
    val half = if (word.isEmpty()) g[i + 3].trim().firstOrNull()?.lowercaseChar()
        else if (word.endsWith("midnight", true)) 'a' else 'p'
    val plain = detail.isEmpty() && half == null
    val padded = g[i + 1].startsWith('0')
    val full = hour > 12 || padded || 'h' in detail.lowercase()
    fun time(marker: Char? = half, min: Int = minutes): LocalTime? {
        if (min !in 0..59 || hour !in 0..23 || marker != null && hour !in 1..12) return null
        return LocalTime.of(if (marker == null) hour else hour % 12 + if (marker == 'p') 12 else 0, min)
    }
}

internal typealias Times = Pair<LocalTime, LocalTime?>
private class Slot(val time: Times, val lead: String, val tail: String, val name: String = lead) {
    val early get() = prep.containsMatchIn(name) || by.containsMatchIn(lead)
    val begins get() = !early && (begin.containsMatchIn(name) || stage.containsMatchIn(name))
    val named get() = threeLetters.containsMatchIn(weekday.replace(name, ""))
}
private val threeLetters = rx("""(?!from|onwards|sharp)\b\p{L}{3}""")
internal val stop = rx("""\b(?:until|till|ends?|finish(?:es)?)(?: at)?[ :]{1,3}$""")
private val onlyEnd = rx("""(?:^|[#•,|] ?)to $""") // "to 7.30 am" with nothing before it: the start is missing.
private fun choose(slots: List<Slot>): Times? {
    // Separate admission and closing times can be on different lines.
    var i = slots.indexOfFirst { !stop.containsMatchIn(it.lead) && !onlyEnd.containsMatchIn(it.lead) }
    if (i < 0) return null
    // An hour that is called the start wins over the ones that people come early for.
    val first = slots[i]
    if (first.time.second == null && first.named && !first.begins)
        slots.indices.firstOrNull { it > i && slots[it].begins && slots[it].time.first > first.time.first && !stop.containsMatchIn(slots[it].lead) }?.let { i = it }
    while (i < slots.lastIndex && slots[i].time.second == null) {
        val a = slots[i]
        val b = slots[i + 1]
        if (stop.containsMatchIn(b.lead) || b.tail.trimStart().startsWith("finish", true)) return a.time.first to b.time.first
        if (!a.early && !a.tail.trimStart().startsWith("doors", true) && !forStart.containsMatchIn(b.lead)) break
        i++
    }
    return slots[i].time
}
internal fun findTimes(line: String): Pair<LocalTime, LocalTime?>? = choose(slots(line, false, true))
private fun slots(line: String, dated: Boolean, field: Boolean, early: Boolean = false, late: Boolean = false): List<Slot> {
    // A day cannot also be the start of a range or a dotted hour.
    val s = calendar.replace(clean(line), "#")
    val am = morning.containsMatchIn(s) || early && simple.containsMatchIn(s)
    val pm = evening.containsMatchIn(s) || late && simple.containsMatchIn(s)
    val show = stage.containsMatchIn(s)
    val noonish = afternoon.containsMatchIn(s)
    var fallback: Slot? = null
    fun read(m: MatchResult): Times? {
        val g = m.groupValues
        val a = Hour(g, 1)
        val b = if (g[5].isEmpty()) null else Hour(g, 6)
        val lead = s.substring(maxOf(0, m.range.first - 24), m.range.first)
        val tail = s.substring(m.range.last + 1, minOf(s.length, m.range.last + 24))
        if (b == null) {
            val implied = cue.containsMatchIn(lead) && (am || pm || (show || noonish) && a.hour in 1..8 || spoken.containsMatchIn(lead) && a.hour in 1..6)
            if (a.plain && !implied && !inDay.containsMatchIn(tail) && !(pm && tail == " sharp")) return null
            if (a.detail.trim().equals("h", true) && !a.padded && a.hour < 7) return null // Short durations.
            if (a.detail.startsWith('.') && a.half == null && !dated && !field && s != m.value && !tail.startsWith(" Uhr", true) && !stageCue.containsMatchIn(lead) && !by.containsMatchIn(lead) && !tailCue.containsMatchIn(tail)) return null
            if (a.word.isNotEmpty() && !a.word.startsWith("12") && !cue.containsMatchIn(lead) && s != m.value) {
                // A title may contain "Midnight". Prefer any actual clock on that line.
                if (dated || field && tail.isBlank()) fallback = a.time()?.let { Slot(it to null, lead, tail) }
                return null
            }
        } else if (a.plain && b.plain && !am && !pm && !noonish && !g[5].equals("till", true)) return null
        // Some posters use a dash for minutes, as in 8-15PM.
        if (a.plain && b != null && b.hour > 12 && b.half != null && b.detail.isEmpty()) return a.time(b.half, b.hour)?.let { it to null }
        var end = b?.time()
        var start = a.time() ?: return null
        if (a.half == null && !a.full) {
            if (b?.half != null && end != null) {
                val same = a.time(b.half) ?: return null
                start = if (same < end) same else same.plusHours(12)
            } else if (b?.full != true && !am) {
                if (a.hour in 1..6 || pm && a.hour in 7..11 || show && b == null && a.hour in 7..8) start = start.plusHours(12)
            }
        }
        // Choose the nearer end unless its spelling fixes the hour.
        if (end != null && b != null && !b.full && b.half == null && end.hour < 12 && end < start && end.plusHours(12) >= start) end = end.plusHours(12)
        return start to end
    }
    val hits = mutableListOf<Slot>()
    var from = 0
    for (m in clocks.findAll(s)) {
        val time = read(m) ?: continue
        val end = m.range.last + 1
        hits.add(Slot(time, s.substring(from, m.range.first), s.substring(end, minOf(s.length, end + 24))))
        from = end
        if (hits.size == 4) break
    }
    // The name of an hour stands before it ("Doors 7pm"), or behind every hour of the line ("7pm Doors • 8pm Show").
    if (hits.isNotEmpty() && weekday.replace(hits.first().lead, "").none(Char::isLetter) && hits.last().tail.any(Char::isLetter))
        return hits.mapIndexed { i, h -> Slot(h.time, h.lead, h.tail, hits.getOrNull(i + 1)?.lead ?: h.tail) }
    return hits.ifEmpty { listOfNotNull(fallback) }
}
