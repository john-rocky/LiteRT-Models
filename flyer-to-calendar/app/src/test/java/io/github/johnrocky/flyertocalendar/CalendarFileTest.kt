package io.github.johnrocky.flyertocalendar

import java.time.Instant
import java.time.LocalDate
import java.time.LocalTime
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CalendarFileTest {
    private val june = LocalDate.of(2027, 6, 4)
    private val now = Instant.parse("2026-12-29T10:15:00Z")
    private fun lines(vararg events: Event) = calendarFile(events.toList(), now).replace("\r\n ", "").split("\r\n")

    @Test fun writesOneEntryForEachEvent() {
        assertEquals(listOf(
            "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Flyer to Calendar//EN",
            "BEGIN:VEVENT", "UID:20261229T101500Z-0@flyertocalendar", "DTSTAMP:20261229T101500Z",
            "DTSTART:20270604T190000", "DTEND:20270604T213000", "SUMMARY:Soup\\, Songs\\; Stories", "LOCATION:Hall A", "END:VEVENT",
            "BEGIN:VEVENT", "UID:20261229T101500Z-1@flyertocalendar", "DTSTAMP:20261229T101500Z",
            "DTSTART;VALUE=DATE:20270605", "DTEND;VALUE=DATE:20270606", "SUMMARY:Open Day", "END:VEVENT", "END:VCALENDAR", "",
        ), lines(Event("Soup, Songs; Stories", june, LocalTime.of(19, 0), LocalTime.of(21, 30), "Hall A"), Event("Open Day", june.plusDays(1))))
    }

    @Test fun endsAnHourLaterOrAfterMidnight() {
        assertTrue("DTEND:20270604T200000" in lines(Event("A", june, LocalTime.of(19, 0))))
        assertTrue("DTEND:20270605T010000" in lines(Event("A", june, LocalTime.of(21, 0), LocalTime.of(1, 0))))
    }

    @Test fun foldsLongLines() {
        val file = calendarFile(listOf(Event("A ".repeat(90), june)), now)
        assertTrue(file.split("\r\n").all { it.length <= 61 })
    }
}
