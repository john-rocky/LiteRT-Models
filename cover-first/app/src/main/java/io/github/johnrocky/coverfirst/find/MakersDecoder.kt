// Ported to Kotlin from LiquidAI/LFM2.5-Encoder-350M-PII-Detector (LFM Open License v1.0, see licenses/LFM-1.0.txt). Changed: rewritten in Kotlin.
package io.github.johnrocky.coverfirst.find

object MakersDecoder {
    private val authoritative = mapOf(
        "contact.email" to py("""\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"""),
        "credential.jwt" to py("""\beyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"""),
        "credential.api_key" to py(
            """\b(?:AKIA[0-9A-Z]{16}|sk-(?:proj-)?[A-Za-z0-9]{20,}|sk-ant-api03-[A-Za-z0-9_\-]{20,}|""" +
            """ghp_[A-Za-z0-9]{36}|AIza[0-9A-Za-z_\-]{35}|xox[baprs]-[A-Za-z0-9\-]{10,}|hf_[A-Za-z0-9]{30,})\b"""
        ),
        "credential.private_key" to py("""-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"""),
        "credential.connection_string" to py("""\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]+:[^\s:@/]+@[^\s/]+"""),
        "financial.iban" to py("""\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}[ ]?[A-Z0-9]{1,3}\b"""),
        "financial.crypto_wallet" to py("""\b(?:0x[a-fA-F0-9]{40}|bc1[a-z0-9]{25,90}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b"""),
        "device.mac_address" to py("""\b(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b"""),
        "location.gps_coordinates" to py("""[\-+]?\d{1,3}\.\d{3,}\s*,\s*[\-+]?\d{1,3}\.\d{3,}"""),
        "online.url" to py("""\bhttps?://[^\s]+"""),
        "identity.ssn" to py("""\b\d{3}-\d{2}-\d{4}\b"""),
        "contact.ip_address" to py("""\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"""),
        "financial.credit_card" to py("""\b(?:\d[ \-]?){13,19}\b"""),
        "financial.swift_bic" to py("""\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b"""),
        "device.imei" to py("""\b\d{15}\b"""),
    )

    private val snap = mapOf(
        "contact.phone" to py("""(?<!\d{1,2})(?:\+?\d{1,3}[ \-.]?)?(?:\(\d{2,4}\)[ \-.]?)?\d{2,4}[ \-.]?\d{3}[ \-.]?\d{3,4}(?!\d)"""),
        "identity.date_of_birth" to py(
            """\b(?:\d{1,2}[\/.\-]\d{1,2}[\/.\-]\d{2,4}|\d{4}[\/.\-]\d{1,2}[\/.\-]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|""" +
            """Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|""" +
            """Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b"""
        ),
        "financial.amount" to py(
            """(?:[$€£¥]\s?\d[\d.,]*(?:\s?[KMB])?|\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD)\s?\d[\d.,]*(?:\s?[KMB])?\b|""" +
            """\b\d[\d.,]*\s?(?:USD|EUR|GBP|dollars|euros)\b)"""
        ),
        "contact.postal_code" to py("""\b(?:\d{5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2})\b"""),
    )

    private val latin = py("""[0-9A-Za-zÀ-ÖØ-öø-ÿ]""")
    private val swiftCue = py("""(?i)(swift|bic)""")

    private val nonLatin = py("""[Ѐ-ӿ֐-ۿऀ-ॿ฀-๿぀-ヿ㐀-鿿가-힯豈-﫿]""")
    private val ibanShape = py("""[A-Z]{2}\d{2}[A-Z0-9]{11,30}""")

    private fun luhn(value: String): Boolean {
        val digits = value.codePoints().map { Character.digit(it, 10) }.filter { it >= 0 }.toArray()
        if (digits.size !in 12..19) return false
        var sum = 0
        for ((i, d) in digits.withIndex()) {
            val n = if (i % 2 == digits.size % 2) d * 2 else d
            sum += if (n > 9) n - 9 else n
        }
        return sum % 10 == 0
    }

    private fun iban(value: String): Boolean {
        val compact = value.replace(" ", "").uppercase()
        if (!ibanShape.matches(compact)) return false
        // Reduce as we go so long account numbers cannot overflow.
        val codes = compact.codePoints().toArray()
        var remainder = 0
        for (i in codes.indices) {
            val n = Character.digit(codes[(i + 4) % codes.size], 36)
            remainder = (remainder * (if (n >= 10) 100 else 10) + n) % 97
        }
        return remainder == 1
    }

    private fun valid(text: String, type: String, match: MatchResult): Boolean = when (type) {
        "financial.credit_card", "device.imei" -> luhn(match.value)
        "financial.iban" -> iban(match.value)
        "financial.swift_bic" -> {
            val end = match.range.first
            val start = text.offsetByCodePoints(end, -minOf(12, text.points(0, end)))
            digit.containsMatchIn(match.value) || swiftCue.containsMatchIn(text.substring(start, end))
        }
        else -> true
    }

    private fun formats(text: String): List<Span> {
        val result = mutableListOf<Span>()
        for ((type, pattern) in authoritative) {
            for (match in pattern.findAll(text)) {
                val span = match.span(type)
                if (result.none(span::overlaps) && valid(text, type, match)) result.add(span)
            }
        }
        return result
    }

    private fun expand(text: String, span: Span): Span {
        val match = snap[span.type]?.findAll(text)?.firstOrNull {
            it.range.first < span.end && it.range.last >= span.start
        }
        if (match != null) return match.span(span.type)

        // Extend split Latin words without joining adjacent names in other scripts.
        var (start, end) = span
        fun insideWord(i: Int) = i in 1 until text.length &&
            latin.matchesAt(text, i - 1) && latin.matchesAt(text, i)
        while (insideWord(start)) start--
        while (insideWord(end)) end++
        return span.copy(start = start, end = end)
    }

    private fun merge(base: List<Span>, added: List<Span>, types: Set<String>): List<Span> {
        val kept = base.filterNot { it.type in types && added.any(it::overlaps) }
        return (kept + added).distinct().sortedWith(spanOrder)
    }

    fun decode(text: String, modelSpans: List<Span>): List<Span> {
        val auth = formats(text)
        val model = modelSpans.filterNot { it.type in authoritative }.map { expand(text, it) }
        val base = (model + auth).distinct().filter {
            val fragment = text.substring(it.start, it.end).trim(Char::isSpace)
            fragment.points() >= if (nonLatin.containsMatchIn(fragment)) 2 else 3
        }.sortedWith(spanOrder)

        // The reference only enters the field-shape tier when it found an ID cue.
        val ids = ContextCued.ids(text)
        if (ids.isEmpty()) return base
        val claimed = base.filter { it.type in authoritative }
        fun available(span: Span) = claimed.none(span::overlaps)
        val withIds = merge(base, ids.filter(::available), CuePatterns.ids.keys)
        val fields = ContextCued.fields(text).filter(::available).map { span ->
            if (span.type != "financial.amount") return@map span
            var end = span.end
            while (end > span.start && text[end - 1] in ".,;") end--
            span.copy(end = end)
        }
        return merge(withIds, fields, snap.keys)
    }
}
