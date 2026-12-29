package io.github.johnrocky.flyertocalendar

import java.time.LocalDate
import java.time.LocalTime
import org.junit.Assert.assertEquals
import org.junit.Test

class EventsTest {
    private val today = LocalDate.of(2026, 12, 29)
    private fun june(day: Int) = LocalDate.of(2027, 6, day)
    private fun time(hour: Int, minute: Int = 0) = LocalTime.of(hour, minute)

    @Test fun keepsProgrammeOrderAndLocalVenues() {
        val answer = "Spring Season\nJune 11 • Night Music • 7pm @ River Hall\nJune 4 • Wind Trio • 2-4pm @ West Park"
        assertEquals(listOf(
            Event("Night Music", june(11), time(19), null, "River Hall"),
            Event("Wind Trio", june(4), time(14), time(16), "West Park"),
        ), readEvents(answer, today))
    }

    @Test fun readsNamesUnderDaysAndSharesTheHall() {
        val answer = "This Month\n4 June\nPoetry Night\n7 pm\n11 June\nComedy Night\n8:30 pm\nCity Hall"
        assertEquals(listOf(
            Event("Poetry Night", june(4), time(19), null, "City Hall"),
            Event("Comedy Night", june(11), time(20, 30), null, "City Hall"),
        ), readEvents(answer, today))
    }

    @Test fun readsSessionsUnderOneDay() {
        assertEquals(listOf(
            Event("Paper Planes", june(5), time(10), time(11), "Studio B"),
            Event("Kite Making", june(5), time(14), time(16), "Studio B"),
        ), readEvents("Flying Day\n5 June\n10–11 am Paper Planes\n2–4 pm Kite Making\nVenue: Studio B", today))
    }

    @Test fun respectsDateOrderAndMultipleCurtains() {
        val answer = "On Thin Ice\n04/06 7.30pm\n05/06 2.30pm and 7.30pm\nGrand Theatre"
        val first = Event("On Thin Ice", june(4), time(19, 30), null, "Grand Theatre")
        assertEquals(listOf(first, first.copy(date = june(5), start = time(14, 30)), first.copy(date = june(5))),
            readEvents(answer, today, false))
    }

    @Test fun readsBothEndsOfShortRuns() {
        assertEquals((4..10).map { june(it) }, readEvents("Film Week\n4–10 June\nTown Hall", today).map { it.date })
        assertEquals(listOf(june(30), june(30).plusDays(1)),
            readEvents("Flea Market\nJune 30 to July 1\nLake Park", today).map { it.date })
    }

    @Test fun assignsHoursToThePrintedWeekdays() {
        val answer = "Summer Fair\n4–6 June\nFri 4–9 pm\nSat & Sun 10 am–4 pm\nGreen Park"
        val fair = Event("Summer Fair", june(4), time(16), time(21), "Green Park")
        val weekend = fair.copy(date = june(5), start = time(10), end = time(16))
        assertEquals(listOf(fair, weekend, weekend.copy(date = june(6))), readEvents(answer, today))
    }

    @Test fun ignoresOtherDatesAndAdmissionTimes() {
        val answer = "Star Walk\nJune 4 • Gates 7 pm / Show 8 pm\nJune 5 • Gates 6 pm / Show 7 pm\nHill Park\nRain date June 6\nBook by May 28"
        val walk = Event("Star Walk", june(4), time(20), null, "Hill Park")
        assertEquals(listOf(walk, walk.copy(date = june(5), start = time(19))), readEvents(answer, today))
    }

    @Test fun keepsSingleEventsExactly() {
        val original = "The Travellers\nMonday June 4\nDoors 6 PM • Show 7 PM\nTheatre Royal"
        for (extra in listOf("", original, "Rain date June 9", "RSVP by June 1", "Tickets go on sale May 1 at noon",
            "Book by May 9", "Box office 10am–4pm", "Since 1987", "Please reply by May 8")) {
            val answer = "$original\n$extra"
            assertEquals(listOf(readEvent(answer, today)), readEvents(answer, today))
        }
        for (run in listOf("June 4–11", "4 June to 7 July")) {
            val answer = "Exhibition\n$run\nWest Gallery"
            assertEquals(listOf(readEvent(answer, today)), readEvents(answer, today))
        }
    }

    @Test fun skipsUndatedText() {
        for (text in listOf("", "Lost scarf", "Office hours\nMon–Fri 10am–4pm", "Date: Not specified\nTime: 2 pm & 4 pm")) {
            assertEquals(emptyList<Event>(), readEvents(text, today))
        }
    }

    @Test fun stopsAtTwelve() {
        val text = (15 downTo 1).joinToString("\n") { "June $it • Film $it • 7pm" }
        assertEquals((15 downTo 4).map { june(it) }, readEvents(text, today).map { it.date })
    }

    @Test fun honoursTheOriginalDateGate() {
        for (text in listOf("Film Club\nFri–Sun\n7pm", "Film Club\nFri 7pm\nSat 2pm & 7pm")) {
            assertEquals(null, readEvent(text, today).date)
            assertEquals(emptyList<Event>(), readEvents(text, today))
        }
        val dated = "Weekly Dance\nEvery Tuesday from 5 January\n8pm\nVillage Hall"
        assertEquals(listOf(readEvent(dated, today)), readEvents(dated, today))
    }

    @Test fun readsParallelNamedSessions() {
        val text = "Open House\nJune 5\n10am Clay Workshop @ West Hall\n10am Wood Carving @ East Hall"
        assertEquals(listOf(
            Event("Clay Workshop", june(5), time(10), null, "West Hall"),
            Event("Wood Carving", june(5), time(10), null, "East Hall"),
        ), readEvents(text, today))
    }

    @Test fun readsTheSameShowAtEachPrintedTime() {
        val text = "Title: The Visit\nDate: June 4 & 11, 2027\nTime: 2 and 7 pm\nPlace: Swan Theatre"
        val show = Event("The Visit", june(4), time(14), null, "Swan Theatre")
        assertEquals(listOf(show, show.copy(start = time(19)), show.copy(date = june(11)),
            show.copy(date = june(11), start = time(19))), readEvents(text, today))
    }

    @Test fun readsASaleNoticeOnTwoLinesAsOneNotice() {
        val text = "Dance Party\nJune 12 • 7 pm\nCentral Hall\nTickets go on sale\nMay 1 9am\nBox office hours\n10am–4pm"
        assertEquals(listOf(readEvent(text, today)), readEvents(text, today))
    }

    @Test fun keepsOtherEventsBesideALongExhibition() {
        val programme = "Gallery Season\nJune 1 – July 15 • On the Water\nJune 9 • Print Workshop • 3pm\nWest Gallery"
        assertEquals(listOf(
            Event("On the Water", june(1), null, null, "West Gallery"),
            Event("Print Workshop", june(9), time(15), null, "West Gallery"),
        ), readEvents(programme, today))
    }

    @Test fun readsAnHourWithALabelAsAnHourOfTheEvent() {
        val auction = readEvents("Lost Bicycle Auction\nJune 12\nAuction starts 11:00\nViewing from 10:00\nCity Works Yard", today)
        assertEquals(listOf(june(12) to time(11)), auction.map { it.date to it.start })
        val congress = Event("Harbour Chess Congress", june(5), time(10), null, "Pier Hotel")
        assertEquals(listOf(congress, congress.copy(date = june(6), start = time(9, 30))),
            readEvents("Harbour Chess Congress\n5–6 June\nSaturday round 1 at 10.00\nSunday play resumes at 9.30\nPier Hotel", today, false))
    }

    @Test fun readsTheStepsOfOneEventAsOneEvent() {
        fun starts(vararg lines: String) = readEvents("Harbour 5K\nJune 12\n${lines.joinToString("\n")}\nOld Quay Hall", today).map { it.title to it.start }
        assertEquals(listOf("Harbour 5K" to time(9)), starts("7:30 AM • Packet pickup", "8:45 AM • Group stretch", "9 AM • Run starts"))
        assertEquals(listOf("Harbour 5K" to time(18)), starts("5.30 pm – names in", "6 pm – play begins"))
        assertEquals(listOf("Boat Race" to time(11), "Tug of War" to time(13)), starts("10 am Registration", "11 am Boat Race", "1 pm Tug of War"))
    }

    @Test fun leavesOutADayUntilWhichToAnswer() {
        val text = "Harvest Supper\nJune 12 • 6 pm\nVillage Hall\nNames for the list by June 4\nCloud date June 13"
        assertEquals(listOf(Event("Harvest Supper", june(12), time(18), null, "Village Hall")), readEvents(text, today))
        val race = "Harbour 5K\nJune 12\n8 AM\nOld Quay Hall"
        for (extra in listOf("$20 through 5/3", "Last day to enter June 1", "Weather backup June 19", "Passes available from May 2", "Entries close May 28"))
            assertEquals(extra, listOf(Event("Harbour 5K", june(12), time(8), null, "Old Quay Hall")), readEvents("$race\n$extra", today))
    }

    @Test fun readsThisSaturdayAndThisSunday() {
        val first = Event("Sea Swim", LocalDate.of(2027, 1, 2), time(11), null, "Long Beach")
        assertEquals(listOf(first, Event("Beach Clean", LocalDate.of(2027, 1, 3), time(10), time(12), "Old Harbour")),
            readEvents("This Saturday • 11am\nSea Swim\nLong Beach\nThis Sunday • 10am–12 noon\nBeach Clean\nOld Harbour", today))
        assertEquals(3, readEvents("Winter Book Sale\nThis Fri–Sun\n10am–4pm each day\nThe Old School", today).size)
    }

    @Test fun joinsATitleThatCameOnTwoLines() {
        val text = "Here is the text on the poster, line by line:\n\n**TUESDAY EVENINGS**\nBead Weaving\nfor Beginners\n8, 15 and 22 June\n7.00–9.00pm\nThe Craft Barn, Sligo"
        val first = Event("Bead Weaving for Beginners", june(8), time(19), time(21), "The Craft Barn, Sligo")
        assertEquals(listOf(first, first.copy(date = june(15)), first.copy(date = june(22))), readEvents(text, today, false))
    }

    @Test fun readsAPosterThatCameTwiceOnce() {
        val poster = "RIVER DAY • 12 JUNE\n9 am • Duck Race\nNorth Lock\n11 am • Raft Race\nSouth Lock\nBring a towel"
        assertEquals(2, readEvents(poster, today, false).size)
        assertEquals(readEvents(poster, today, false), readEvents("$poster\n\n$poster", today, false))
    }
}
