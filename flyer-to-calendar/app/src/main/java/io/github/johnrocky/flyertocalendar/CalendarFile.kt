package io.github.johnrocky.flyertocalendar

import java.time.Instant
import java.time.LocalDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

/** From when to when an event with a date stands in a calendar: an hour if its end is unknown, the whole day if its start is. */
internal fun Event.span(): Pair<LocalDateTime, LocalDateTime> {
    val day = date!!
    val from = start ?: return day.atStartOfDay() to day.plusDays(1).atStartOfDay()
    val to = end ?: return day.atTime(from) to day.atTime(from).plusHours(1)
    return day.atTime(from) to (if (to > from) day else day.plusDays(1)).atTime(to)
}

/** Several events as one calendar file (RFC 5545). The hours carry no time zone: they are those of the place where the file is opened. */
internal fun calendarFile(events: List<Event>, now: Instant = Instant.now()): String {
    val stamp = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss'Z'").withZone(ZoneOffset.UTC).format(now)
    fun words(text: String) = text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", " ")
    val lines = events.flatMapIndexed { i, event ->
        val (from, to) = event.span()
        val form = if (event.start == null) ";VALUE=DATE:" to "yyyyMMdd" else ":" to "yyyyMMdd'T'HHmmss"
        fun time(name: String, at: LocalDateTime) = name + form.first + at.format(DateTimeFormatter.ofPattern(form.second))
        listOfNotNull("BEGIN:VEVENT", "UID:$stamp-$i@flyertocalendar", "DTSTAMP:$stamp", time("DTSTART", from), time("DTEND", to),
            event.title?.let { "SUMMARY:" + words(it) }, event.place?.let { "LOCATION:" + words(it) }, "END:VEVENT")
    }
    return (listOf("BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Flyer to Calendar//EN") + lines + "END:VCALENDAR")
        .joinToString("") { it.chunked(60).joinToString("\r\n ") + "\r\n" } // a long line goes on after a space
}
