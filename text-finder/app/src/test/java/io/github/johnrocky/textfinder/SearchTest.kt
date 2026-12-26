package io.github.johnrocky.textfinder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SearchTest {
    private fun truth(): Map<String, List<String>> {
        val json = checkNotNull(javaClass.getResourceAsStream("/truth.json")).bufferedReader().use { it.readText() }
        // This fixture consists of a flat object of filename keys and arrays of unescaped strings.
        val entry = Regex("\"([^\"]+)\"\\s*:\\s*\\[([^\\]]*)]")
        val line = Regex("\"([^\"]*)\"")
        return entry.findAll(json).associate { match ->
            match.groupValues[1] to line.findAll(match.groupValues[2]).map { it.groupValues[1] }.toList()
        }.also { assertEquals(30, it.size) }
    }

    @Test fun searchesTheThirtyTruthPhotos() {
        val photos = truth()
        val expected = mapOf(
            "wifi" to "01_wifi.png",
            "sunflower" to "01_wifi.png",
            "sunflower-42" to "01_wifi.png",
            "Password" to "01_wifi.png",
            "0142" to "02_lostcat.jpg",
            "Room 3A" to "03_room.png",
            "room3a" to "03_room.png",
            "locker" to "08_lockers.jpg",
        )
        for ((query, file) in expected) {
            assertEquals(query, setOf(file), photos.filterValues { matchesPhoto(it, query) }.keys)
        }
        assertEquals(photos.keys, photos.filterValues { matchesPhoto(it, "") }.keys)
        assertTrue(photos.filterValues { matchesPhoto(it, "zzzz") }.isEmpty())
    }

    @Test fun removesExactlyTheSpecifiedSeparatorsAndMatchesWithinALine() {
        assertTrue(matchesLine("Room_3.A: Wi-Fi", "ROOM 3A.WI_FI"))
        assertTrue(matchesLine("Please call 555-0142", "0142"))
        assertFalse(matchesLine("Room, 3A", "room3a"))
        assertFalse(matchesPhoto(listOf("Room", "3A"), "room3a"))
        assertTrue(matchesPhoto(emptyList(), ""))
    }

    @Test fun findsWhatIsTypedInFullWidth() {
        assertTrue(matchesLine("Please call 555-0142", "\uFF10\uFF11\uFF14\uFF12"))
        assertTrue(matchesLine("Password: sunflower-42", "\uFF33\uFF55\uFF4E\uFF46\uFF4C\uFF4F\uFF57\uFF45\uFF52\uFF0D\uFF14\uFF12"))
        assertFalse(matchesLine("Please call 555-0142", "\uFF10\uFF11\uFF14\uFF13"))
    }
}
