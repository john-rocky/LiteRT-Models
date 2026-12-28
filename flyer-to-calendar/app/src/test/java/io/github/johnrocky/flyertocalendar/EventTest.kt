package io.github.johnrocky.flyertocalendar

import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalTime
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The answers here are what the model wrote for our own flyers and for old theater posters. */
class EventTest {
    private val today = LocalDate.of(2026, 12, 26)

    private fun time(h: Int, m: Int = 0) = LocalTime.of(h, m)

    @Test fun readsTheLinesOfAFlyerInTheirOrder() {
        assertEquals(
            Event("Community Garden Day", LocalDate.of(2027, 3, 20), time(10), time(14), "North park, main gate"),
            readEvent("Community Garden Day\nSaturday, March 20\n10:00 am - 2:00 pm\nNorth park, main gate\nBring gloves.\nSeeds and tools provided.", today),
        )
        assertEquals(
            Event("Winter Choir Concert", LocalDate.of(2027, 2, 12), time(19), null, "School hall, east wing"),
            readEvent("Here is the event information extracted from the image:\n\n**Winter Choir Concert**\nFriday, February 12\nDoors 6:30 pm, starts 7:00 pm\nSchool hall, east wing\nFree entry. All welcome!", today),
        )
        assertEquals(
            Event("Book Swap!", LocalDate.of(2027, 1, 10), time(15), time(17), "Town library, upstairs room"),
            readEvent("Here is the event added to your calendar:\n\n**Book Swap!**\n\nSunday, January 10\n3 pm to 5 pm\n\nTown library, upstairs room\n\nBring 1-3 books you've finished, take home new ones.", today),
        )
    }

    @Test fun takesTheTitleFromBeforeTheDateAndThePlaceFromItsWords() {
        assertEquals(
            Event("Carmen", LocalDate.of(2027, 3, 15), time(20, 15), null, "MUNICIPAL AUDITORIUM"),
            readEvent("Here is the event added to your calendar:\n\nMUNICIPAL AUDITORIUM\nLONG BEACH\nCarmen\nMAR 15\n8:15 P.M.\n25¢ - 40¢", today),
        )
        assertEquals(
            Event("CARMEN", today, time(20, 15), null, "PHILHARMONIC AUDITORIUM"),
            readEvent("**CARMEN**\n**PHILHARMONIC AUDITORIUM**\n**DEC. 26-28-30**\n**8:15 PM**\n**LOCAL**", today),
        )
        assertEquals(
            Event("MAMLOCK", LocalDate.of(2027, 11, 22), time(20, 30), null, "Y.M.H.A. BOROUGH PARK"),
            readEvent("MAMLOCK\nMON. NOV. 22\n8:30 P.M.\nY.M.H.A. BOROUGH PARK\n4910 14TH AVE.\nBROOKLYN", today),
        )
    }

    @Test fun namedLinesWin() {
        assertEquals(
            Event("Wild Birds", LocalDate.of(2027, 8, 12), null, null, "1320 S. Figueroa"),
            readEvent("Here is the event information extracted from the poster:\n\n**MUSART THEATRE**\n**OPENS AUG 12TH**\n\n*   **Title:** Wild Birds\n*   **Date:** August 12th\n*   **Time:** Not specified\n*   **Place:** 1320 S. Figueroa", today),
        )
        assertEquals("No Exit", readEvent("Title: No Exit\nDate: May 2\nTime: None\nPlace: N/A", today).title)
        assertNull(readEvent("Title: No Exit\nDate: May 2\nTime: None\nPlace: N/A", today).place)
    }

    @Test fun readsSentences() {
        assertEquals(
            Event("The Fool", LocalDate.of(2027, 11, 3), null, null, "Mason Theatre at 127 So. Broadway", DayOfWeek.TUESDAY),
            readEvent("The event is titled \"The Fool\".\nThe date is Tuesday, November 3rd.\nThere is no specific time listed on the poster.\nThe place is Mason Theatre at 127 So. Broadway.", today),
        )
    }

    @Test fun takesTheNameInQuotationMarksOrBelowTheDate() {
        assertEquals(
            Event("WILD BIRDS", LocalDate.of(2027, 8, 12), null, null, "MUSART THEATRE"),
            readEvent("MUSART THEATRE\nOPENS AUG.12TH\n\"WILD BIRDS\"\nADMISSION 25¢\n1320 S. FIGUEROA", today),
        )
        assertEquals("Wild Birds", readEvent("Aug 12\nTickets 25¢\nWild Birds", today).title)
        assertEquals("Movie Night in the Park", readEvent("Movie Night in the Park\nSaturday, June 5\n7 pm\nRiver Park\nBring a blanket", today).title)
        assertEquals("Punch & Judy", readEvent("Punch & Judy\nAfternoons at 2:30\nFriday Night at 8.\nJanuary 26-27\nArt Center", today).title)
    }

    @Test fun aLineWithOnlyADayIsNoTitle() {
        assertEquals("GLENCAIRN", readEvent("FEDERAL PRESENTS\nGLENCAIRN\nFRIDAY EVE\nAT AUG 5TH\n8:30 PM\nIRVINE AUDITORIUM", today).title)
        assertEquals("Sunday Market", readEvent("Sunday Market\nMay 2\n9 am", today).title)
    }

    @Test fun saysWhenThePrintedWeekdayDoesNotFit() {
        assertEquals(DayOfWeek.MONDAY, readEvent("Swim meet\nMonday, March 20\n9 am\nCity pool", today).weekday)
        assertNull(readEvent("Swim meet\nSaturday, March 20\n9 am\nCity pool", today).weekday)
    }

    @Test fun withoutADateThereIsNoEvent() {
        assertTrue(readEvent("A cat sits on a chair.", today).empty)
        assertTrue(readEvent("Market 5 opens daily\nMain Street", today).empty)
        assertTrue(readEvent("", today).empty)
        assertTrue(readEvent("Title: Open Day\nDate: Not specified\nTime: 3 pm", today).empty)
    }

    @Test fun findsDates() {
        fun date(text: String) = findDate(text, today)?.date
        assertEquals(LocalDate.of(2027, 5, 27), date("OPENS WED. MAY 27"))
        assertEquals(LocalDate.of(2027, 11, 3), date("Tuesday, Nov. 3rd"))
        assertEquals(LocalDate.of(2028, 3, 20), date("20 March 2028"))
        assertEquals(LocalDate.of(2028, 3, 20), date("March 20, 2028"))
        assertEquals(LocalDate.of(2027, 6, 5), date("JUNE 5-6 ONLY"))
        assertEquals(LocalDate.of(2028, 2, 29), date("February 29"))
        assertNull(date("February 30"))
        assertEquals(LocalDate.of(2027, 6, 5), date("Saturday 5 June 19:30"))
        assertEquals(LocalDate.of(2027, 6, 5), date("5 June 7 pm"))
        assertEquals(LocalDate.of(2027, 6, 5), date("June 5 7 pm"))
        assertEquals(LocalDate.of(2027, 6, 5), date("Doors 7:30 June 5"))
        assertEquals(LocalDate.of(2027, 6, 5), date("Friday 7.30 June 5"))
        assertEquals(LocalDate.of(2027, 3, 20), date("Room 12 March 20, Saturday")) // March 12 is a Friday
    }

    @Test fun findsDatesInDigits() {
        fun date(text: String, monthFirst: Boolean = true) = findDate(text, today, monthFirst)?.date
        assertEquals(LocalDate.of(2027, 1, 16), date("SAT 1/16 7PM"))
        assertEquals(LocalDate.of(2027, 5, 6), date("5/6"))
        assertEquals(LocalDate.of(2027, 6, 5), date("5/6", monthFirst = false))
        assertEquals(LocalDate.of(2027, 5, 27), date("27/5"))
        assertEquals(LocalDate.of(2027, 6, 5), date("Sat 5/6")) // May 6 is a Thursday, June 5 a Saturday
        assertEquals(LocalDate.of(2028, 3, 20), date("3/20/28"))
        assertNull(date("Open 24/7"))
        assertNull(date("1/2 price drinks"))
        assertNull(date("50/50 raffle"))
        assertEquals(
            Event("Food Truck Night", LocalDate.of(2027, 1, 16), time(17), time(21), "City Hall parking lot"),
            readEvent("Food Truck Night\nSAT 1/16\n5-9 PM\nCity Hall parking lot", today),
        )
    }

    @Test fun findsTimes() {
        assertEquals(time(7) to time(9), findTimes("7-9 AM"))
        assertEquals(time(19) to time(21), findTimes("7 to 9 pm"))
        assertEquals(time(10) to time(14), findTimes("10 to 2 pm"))
        assertEquals(time(19, 30) to null, findTimes("Curtain 7:30 P.M."))
        assertEquals(time(19, 30) to null, findTimes("19:30"))
        assertEquals(time(12) to null, findTimes("Noon"))
        assertEquals(time(20) to null, findTimes("Friday Night at 8."))
        assertEquals(time(20, 15) to null, findTimes("8-15PM"))
        assertEquals(time(14, 30) to null, findTimes("Afternoons at 2:30"))
        assertEquals(time(20, 30) to null, findTimes("Friday eve 8:30"))
        assertEquals(time(9) to time(14, 30), findTimes("9:00 - 2:30"))
        assertNull(findTimes("25¢ - 40¢"))
        assertNull(findTimes("Room 12"))
        assertEquals(time(19) to null, findTimes("SAT 1/16 7PM"))
        assertEquals(time(15) to time(17), findTimes("1/16, 3-5 pm"))
        assertEquals(time(19, 30) to null, findTimes("Saturday 5 June 19:30"))
        assertEquals(time(17) to time(20), findTimes("5:00 - 8:00"))
        assertEquals(time(9) to time(17), findTimes("9:00 - 5:00"))
        assertEquals(time(19, 30) to time(1), findTimes("19:30 - 1:00"))
        assertEquals(time(14) to time(16), findTimes("14:00 - 16:00"))
        assertEquals(time(20) to null, findTimes("Show 8:00"))
        assertEquals(time(10) to time(15), findTimes("Car Show 10:00 - 3:00"))
        assertEquals(time(9) to time(17), findTimes("Doors open 9:00 - 5:00"))
        assertEquals(time(19) to null, findTimes("Doors at 7"))
        assertNull(findTimes("Car show at 10"))
    }

    @Test fun keepsOnlyTheFirstAnswerOfARepeatedOne() {
        assertEquals("CEILING\nJune 15th", Reader.clean("CEILING\nJune 15th\n</think>\n\nCEILING\nJune 15th"))
        assertEquals("CEILING", Reader.clean("</think>\n\nCEILING"))
        assertTrue(Reader.goesInCircles("CEILING\nJune 15th\n</think>\n\nCEI"))
        assertTrue(Reader.goesInCircles("ZERO\nBLUE\nBLUE\nBLUE\nBL"))
        assertFalse(Reader.goesInCircles("ZERO\nBLUE\nBLUE\nBLUE"))
        assertFalse(Reader.goesInCircles("</think>\n\nCEILING\nJune"))
    }
}
