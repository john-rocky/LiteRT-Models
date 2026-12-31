package io.github.johnrocky.coverfirst.find

/**
 * What the models miss on phone screens and a careful person would still cover: codes, half-hidden card numbers,
 * the rest of an address, whoever speaks in a chat, where a parcel lies. Works on shapes, line by line; it only ever adds spans.
 */
object CoverRules {
    private const val CAP = "[A-Z][\\w'’-]*"
    private const val STREET = "(?:Street|St|Road|Rd|Lane|Ln|Close|Mews|Terrace|Court|Ct|Way|Drive|Dr|Avenue|Ave|Place|Pl|" +
        "Crescent|Gardens|Grove|Hill|Row|Walk|Square|Parade|Boulevard|Blvd|Circuit|Circle|Loop|Quay|Rise|View|Path|" +
        "Trail|Esplanade|Highway|Hwy)"
    private const val MONTH = "(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
    private const val PAST = "(?:19\\d\\d|20[01]\\d|202[0-3])"

    private val WORD = py("\\S+")
    private val DIGIT = py("\\d")
    private val THREE_DIGITS = py("\\d{3}")
    private val NOT_WORD = Regex("[^\\p{L}\\p{N}_]")
    private val ID_CUE = py(
        "(?i)\\b(order|tracking|parcel|consignment|booking|reservation|confirmation|reference|ref|transaction|receipt|" +
            "ticket|account|acct|card|iban|member|membership|policy|customer|invoice|password|passcode|pin|code|login|" +
            "username|id|claim|pass|passport|registration|reg|vehicle|plate|licen[cs]e|serial|number|no)\\b",
    )
    private val PHONE = py(
        "(?<![\\w$€£.])(?:\\+\\d{1,3}[ -]?)?(?:\\(?\\d{2,5}\\)?[ -]?)?\\d{3,4}[ -]\\d{3,4}(?:[ -]\\d{2,4})?(?![\\w])",
    )
    private val MASKED = py(
        "[•*·xX]{2,}[ -]?\\d{2,6}\\b|(?<=ending )\\d{3,6}\\b|(?<=ending in )\\d{3,6}\\b|(?<=ends in )\\d{3,6}\\b",
    )
    private val TICKET_NAME = py("\\b[A-Z]{2,}(?:-[A-Z]{2,})?/[A-Z]{2,}(?: [A-Z]{2,})?\\b")

    /** A street address by its shape, also when the screen broke the line inside it. */
    private val ADDRESS = py(
        "\\b(?:(?:Unit|Flat|Apt|Apartment|Suite|Level|No\\.?)\\s+\\d+\\w?,?\\s+)?\\d{1,5}[A-Za-z]?(?:[/-]\\d{1,5})?\\s+" +
            "(?:$CAP\\s+){1,3}$STREET\\b",
    )
    private val AT_HOME = py("\\b(?:at|to|from|with|for|and) ($CAP)['’]s\\b")

    /** Letters and digits in one word, or a long number; NOT_A_CODE takes out times, sizes and dates. */
    private val CODE = py(
        "(?=[\\w/-]*\\d)(?=[\\w/-]*[A-Za-z])[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*|\\d{6,}|\\d{3,}(?:-\\d{2,})+",
    )
    private val NOT_A_CODE = py(
        "(?i)\\d+(?:st|nd|rd|th|am|pm|h|hr|hrs|min|mins|m|km|mi|cm|mm|g|kg|mg|lb|lbs|oz|ml|l|x|p|k|gb|mb|tb|mbps|kwh|c|f|d|" +
            "w|s|v|px|in|ft|yo)\\b.*|(?:covid|a|b|m|e|j|i)-?\\d{1,3}|\\d+x\\d+|\\d{1,2}[A-Za-z]|[A-Za-z]\\d{1,2}|" +
            "(?:mp|ps|g|v|rtx|iphone|ipad)\\d+|\\d{1,2}-\\d{1,2}(?:am|pm)?|\\d{4}s",
    )
    private val BLOCK = py("[A-Z]{2,4}|\\d{2,}|(?=\\w*\\d)[A-Z0-9]{2,}")
    private val NOT_A_BLOCK = setOf(
        "AM", "PM", "USD", "GBP", "EUR", "AUD", "CAD", "NZD", "INR", "SGD", "ZAR",
    )
    private val EXPIRY = py(
        "(?i)\\b(?:exp(?:iry|ires)?|valid (?:thru|until|to)|cvv2?|cvc|security code)\\b[:. ]*(?:date )?" +
            "(\\d{2}/\\d{2,4}|\\d{3,4})(?:\\D{1,3}(?:cvv2?|cvc)[: ]*(\\d{3,4}))?",
    )
    private val CVV = py("(?i)\\b(?:cvv2?|cvc)[: ]*(\\d{3,4})\\b")
    private val OLD_DATE = py(
        "\\b(?:\\d{1,2}(?:st|nd|rd|th)? $MONTH,? $PAST|$MONTH \\d{1,2}(?:st|nd|rd|th)?,? $PAST|" +
            "\\d{1,2}[/.-]\\d{1,2}[/.-]$PAST|$PAST-\\d\\d-\\d\\d)\\b",
    )
    private val PREFIX = py("($CAP[^:\\n]{0,28}):(?= \\S)")
    private val NAME = py("$CAP[:,]?|/")
    private val PLACE = py("$CAP,?|\\d[\\w-]*,?")
    private val CAP_WORD = py(CAP)
    private val STATE = py("[A-Z]{2,3},?")
    private val SHORT_NUMBER = py("\\d{2,3}")
    private val NUMBER = py("[\\d.,]+")
    private val NOT_AN_ID = py("[$€£%]|\\d:\\d\\d|^\\d+[.,]\\d\\d$|^20\\d\\d$")
    private val SPEAKER = py("($CAP(?: $CAP){0,2}):(?= \\S)")
    private val GREETING = py(
        "\\b(?:[Hh]i|[Hh]ello|[Hh]ey|[Dd]ear|[Tt]hanks|[Tt]hank you|[Cc]heers|[Mm]orning|[Ee]vening|[Aa]fternoon|" +
            "[Kk]ia ora|[Bb]ye|[Ss]orry),? ($CAP(?: $CAP)?)(?=[,.!?]|$)",
    )
    private val PERSON_FIELD = py(
        "(?:From|To|Recipient|Sender|Passenger|Patient|Client|Guest|Name|Deliver to|Bill to|Sold to|Payee|Ticket holder|" +
            "Card holder|Cardholder|Attendee):? ($CAP(?: $CAP){1,3})$",
    )
    /** Parts of one word that a dot or a bar glues together, a mail address over two lines, a short code after its label. */
    private val GLUE = Regex("[·•|–—]")
    private val GLUED = py("[^\\p{Z}\\t-\\r·•|–—]+")
    private val MAIL = py("[\\w.+-]+@(?:[\\w.-]*[-.])?\\n[\\w-]+(?:\\.[\\w-]+)*|[\\w.+-]+@[\\w-][\\w.-]*")
    private val SHORT_CODE = py(
        "\\b(?i:code|pin|passcode|password|pass|ref|reference|booking|plate|reg|registration)\\b(?: is)?[:#]?\\s+" +
            "((?=[A-Z0-9]*\\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{3,4}\\b(?: [A-Z0-9]{2,4}\\b)*)",
    )
    /** Where a parcel lies: the line under "Left at", or "Left with the neighbour" in one line. */
    private const val DROP = "(?:left (?:at|with|in|by)|safe place|drop[- ]?off (?:spot|location|point)|delivery (?:instructions?|notes?)|parcel location)"
    private val DROP_LABEL = py("(?i)$DROP:?")
    private val DROP_HERE = py(
        "(?i)(?:$DROP: +(\\S.*)|left (?:at|with|in|by) ((?:the |your |a |my )?(?:front|back|side|rear|main|door|porch|garage|shed|gate|" +
            "reception|neighbou?r|concierge|mailroom|lobby|bin|locker)\\b.*))",
    )
    private val OWNER = Regex("(?:'s|’s)$")
    private val TITLE = setOf("dr", "mr", "mrs", "ms", "miss", "prof")
    private val YOU = setOf("you", "me")
    private val ADDRESS_TYPES = setOf("contact.address", "contact.postal_code")
    private val NAME_TYPES = setOf(Persons.PERSON, "speaker", "greeted", "person field", "next to it")

    /** Capitalised words that name a field or a day, never a person or a place. */
    private val LABELS = (
        "from to for at on in by the a an i i'll i'm i've it's is can must did do we you my your our recipient sender " +
            "passenger patient client guest holder name contact address phone mobile email mail order booking ticket " +
            "date time today tomorrow yesterday subject total amount paid pay bank account card reference note notes " +
            "delivery delivered deliver pickup status seat gate flight train platform departs arrives doctor dr monday " +
            "tuesday wednesday thursday friday saturday sunday january february march april may june july august " +
            "september october november december hi hello hey dear thanks thank regards cheers sent received payment " +
            "transfer balance invoice appointment location where when who what anyone found come yes no ok okay sure " +
            "great dispatch street city reminder warning tip step serves ingredients method next update"
        ).split(" ").toSet()

    private class Word(val start: Int, val end: Int, val text: String)

    private fun wordsOf(text: String, offset: Int) =
        WORD.findAll(text).map { Word(offset + it.range.first, offset + it.range.last + 1, it.value) }.toList()

    private fun bare(word: String) = OWNER.replace(word.trim { it in ".,:;!?()\"“”" }, "")

    private fun isLabel(word: String) = bare(word).lowercase() in LABELS

    fun apply(text: String, found: List<Span>): List<Span> {
        val all = found.toMutableList()
        val lines = mutableListOf<Pair<Int, String>>()
        var at = 0
        for (line in text.split("\n")) {
            lines.add(at to line)
            at += line.length + 1
        }
        var before = ""
        for ((offset, line) in lines) {
            val kinds = found.filter { it.start < offset + line.length && it.end > offset }.map { it.type }.toSet()
            oneLine(all, wordsOf(line, offset), kinds, line, offset, before)
            before = line
        }
        wholeText(all, text, lines)
        sameNames(all, text)
        lateShapes(all, text)
        dropSpots(all, lines)
        return all
    }

    private fun MutableList<Span>.hits(start: Int, end: Int) = any { start < it.end && end > it.start }

    private fun MutableList<Span>.hits(word: Word) = hits(word.start, word.end)

    private fun MutableList<Span>.cover(word: Word, type: String) = add(Span(word.start, word.end, type))

    private fun oneLine(
        all: MutableList<Span>, words: List<Word>, kinds: Set<String>, line: String, offset: Int, before: String,
    ) {
        val hasName = Persons.PERSON in kinds
        val hasAddress = kinds.any { it in ADDRESS_TYPES }
        growNamesAndAddresses(all, words, hasName, hasAddress)
        if (hasAddress) {
            // One short word between two covered words of an address: a state, a province.
            for (i in 1 until words.size - 1) {
                if (!all.hits(words[i]) && all.hits(words[i - 1]) && all.hits(words[i + 1]) &&
                    STATE.matches(words[i].text)
                ) all.cover(words[i], "next to it")
            }
        }
        if (ID_CUE.containsMatchIn(line) ||
            (wordsOf(before, 0).size <= 4 && ID_CUE.containsMatchIn(before))
        ) numbersBesideCue(all, words)
        codes(all, words, hasAddress)
        for ((pattern, type) in listOf(PHONE to "phone shape", MASKED to "masked number", TICKET_NAME to "person field")) {
            for (m in pattern.findAll(line)) all.add(Span(offset + m.range.first, offset + m.range.last + 1, type))
        }
        val people = listOf(SPEAKER.matchAt(line, 0) to "speaker") +
            GREETING.findAll(line).map { it to "greeted" } + (PERSON_FIELD.matchAt(line, 0) to "person field")
        for ((match, type) in people) {
            val name = match?.groups?.get(1) ?: continue
            if (name.value.split(" ").none(::isLabel)) {
                all.add(Span(offset + name.range.first, offset + name.range.last + 1, type))
            }
        }
    }

    /** A covered name or address takes the capitalised words and numbers that touch it, never across a stop or a label. */
    private fun growNamesAndAddresses(all: MutableList<Span>, words: List<Word>, hasName: Boolean, hasAddress: Boolean) {
        for (forward in listOf(true, false)) {
            var on = false
            for (word in if (forward) words else words.asReversed()) {
                val last = word.text.last()
                if (all.hits(word)) {
                    on = !(forward && last in ":.!?")
                } else if (on && !isLabel(word.text) && !(!forward && last in ":.!?") &&
                    ((hasName && NAME.matches(word.text)) || (hasAddress && PLACE.matches(word.text)))
                ) {
                    all.cover(word, "next to it")
                } else if (on && !forward && hasName && bare(word.text).lowercase() in TITLE) {
                    all.cover(word, "next to it")
                } else {
                    on = false
                }
            }
        }
    }

    private fun numbersBesideCue(all: MutableList<Span>, words: List<Word>) {
        for (word in words) {
            val value = word.text.trim { it in ".,:;()#" }
            if (!all.hits(word) && DIGIT.containsMatchIn(value) && NOT_WORD.replace(value, "").length >= 4 &&
                !NOT_AN_ID.containsMatchIn(word.text)
            ) all.cover(word, "number beside a cue")
        }
        // The short first block of a longer number.
        for ((word, next) in words.zipWithNext()) {
            if (!all.hits(word) && all.hits(next) && SHORT_NUMBER.matches(word.text) && NUMBER.matches(next.text)) {
                all.cover(word, "number beside a cue")
            }
        }
    }

    /** A code by its shape, and the short blocks that stand beside a covered number: "NP77 4019 2286 CA", "KD68 VNP". */
    private fun codes(all: MutableList<Span>, words: List<Word>, hasAddress: Boolean) {
        for (word in words) {
            val value = word.text.trim { it in ".,:;()#" }
            if (!all.hits(word) && value.codePointCount(0, value.length) >= 5 && CODE.matches(value) &&
                !NOT_A_CODE.matches(value) && !NOT_AN_ID.containsMatchIn(word.text)
            ) all.cover(word, "code shape")
        }
        for (order in listOf(words, words.asReversed())) {
            var on = false
            for (word in order) {
                val value = word.text.trim { it in ".,;()#" }
                if (all.hits(word)) {
                    on = DIGIT.containsMatchIn(value) && !(hasAddress && !THREE_DIGITS.containsMatchIn(value))
                } else if (on && BLOCK.matches(value) && value.lowercase() !in LABELS && value !in NOT_A_BLOCK &&
                    !NOT_AN_ID.containsMatchIn(word.text)
                ) {
                    all.cover(word, "next to a number")
                } else {
                    on = false
                }
            }
        }
    }

    private fun wholeText(all: MutableList<Span>, text: String, lines: List<Pair<Int, String>>) {
        // Whoever stands before a colon at the head of two lines or more is a speaker, however the name is written.
        val heads = linkedMapOf<String, MutableList<Span>>()
        for ((offset, line) in lines) {
            val head = PREFIX.matchAt(line, 0)?.groups?.get(1) ?: continue
            heads.getOrPut(head.value) { mutableListOf() }
                .add(Span(offset + head.range.first, offset + head.range.last + 1, "speaker"))
        }
        for ((head, places) in heads) {
            if ((places.size >= 2 || "(" in head) && bare(head).lowercase() !in YOU &&
                !isLabel(WORD.find(head)!!.value)
            ) all.addAll(places)
        }
        for (pattern in listOf(EXPIRY, CVV)) {
            for (match in pattern.findAll(text)) {
                match.groups.drop(1).filterNotNull().filter { it.value.isNotEmpty() }
                    .forEach { all.add(Span(it.range.first, it.range.last + 1, "card field")) }
            }
        }
        for (m in OLD_DATE.findAll(text)) all.add(Span(m.range.first, m.range.last + 1, "old date"))
        for (m in ADDRESS.findAll(text)) all.add(Span(m.range.first, m.range.last + 1, "address shape"))
        for (m in AT_HOME.findAll(text)) {
            val name = m.groups[1]!!
            if (!isLabel(name.value)) all.add(Span(name.range.first, name.range.last + 1, "greeted"))
        }
    }

    private fun lateShapes(all: MutableList<Span>, text: String) {
        for (word in wordsOf(text, 0)) {
            if (!GLUE.containsMatchIn(word.text)) continue
            for (part in GLUED.findAll(word.text)) {
                val value = part.value.trim { it in ".,:;()#" }
                if (value.length >= 5 && CODE.matches(value) && !NOT_A_CODE.matches(value) &&
                    !NOT_AN_ID.containsMatchIn(part.value)
                ) all.add(part.span("code shape", word.start))
            }
        }
        for (m in MAIL.findAll(text)) all.add(m.span("mail shape"))
        for (m in SHORT_CODE.findAll(text)) {
            val code = m.groups[1]!!.range
            all.add(Span(code.first, code.last + 1, "number beside a cue"))
        }
    }

    private fun dropSpots(all: MutableList<Span>, lines: List<Pair<Int, String>>) {
        for ((i, place) in lines.withIndex()) {
            val (offset, line) = place
            if (i > 0 && DROP_LABEL.matches(lines[i - 1].second) && line.isNotBlank()) {
                all.add(Span(offset, offset + line.length, "drop spot"))
            }
            val here = DROP_HERE.matchEntire(line) ?: continue
            val value = (here.groups[1] ?: here.groups[2])!!.range
            all.add(Span(offset + value.first, offset + value.last + 1, "drop spot"))
        }
    }

    /** A name that was found once is covered wherever it stands on the screen. */
    private fun sameNames(all: MutableList<Span>, text: String) {
        val names = all.filter { it.type in NAME_TYPES }
            .flatMap { span -> wordsOf(text.substring(span.start, span.end), 0).map { bare(it.text) } }
            .filter { CAP_WORD.matches(it) && it.length >= 3 && it.lowercase() !in LABELS }.toSet()
        for (word in wordsOf(text, 0)) {
            if (bare(word.text) in names && !all.hits(word)) all.cover(word, "same name")
        }
    }
}
