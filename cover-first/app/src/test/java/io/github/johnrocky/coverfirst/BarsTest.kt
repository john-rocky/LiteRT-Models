package io.github.johnrocky.coverfirst

import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.ocr.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class BarsTest {
    private val line = ReadLine("ab cd ef", 92.0, Box(10, 8, 110, 28),
        listOf(10, 20, 30, 43, 55, 65, 81, 96, 110).zipWithNext(::Place))

    private fun words(): List<Word> = locateWords(listOf(line), 120, 36) { b ->
        Raster(b.width, b.height, IntArray(b.width * b.height) {
            val x = it % b.width + b.x0
            val y = it / b.width
            // The middle word's first and last strokes extend beyond the CTC estimate.
            if (y in 3..16 && (x in 12..27 || x in 40..69 || x in 84..107) && x != 53) -1
            else 0xff101317.toInt()
        })
    }

    @Test fun partialSpanExpandsToInkWithPaddingAndPreservesNeighbors() {
        val bar = CoverSelection(words(), listOf(Span(4, 5, "person"))).bars().single()
        assertEquals(Box(34, 4, 76, 32), bar.box)
        assertEquals(1..1, bar.words)
        assertTrue(CoverSelection(words(), listOf(Span(2, 3, "space"))).bars().isEmpty())
    }

    @Test fun touchingRunsAndTappingOnAndOff() {
        val selection = CoverSelection(words(), listOf(Span(0, 1, "a"), Span(6, 8, "b")))
        assertEquals(2, selection.bars().size)
        selection.tap(55f, 13f)
        assertEquals(Bar(Box(4, 4, 116, 32), 0..2), selection.bars().single())
        selection.tap(36f, 13f) // Taking the whole line off brings back what the models had covered.
        assertEquals(listOf(0..0, 2..2), selection.bars().map { it.words })
        selection.tap(5f, 34f) // Beside the line.
        assertEquals(2, selection.bars().size)
        selection.tap(82f, 20f)
        assertEquals(0..0, selection.bars().single().words)
        selection.tap(8f, 20f)
        assertTrue(selection.bars().isEmpty())
        selection.tap(82f, 20f)
        assertEquals(0..2, selection.bars().single().words)
    }

    @Test fun lineBreaksAndRotatedWordsUseWholeBoxAndClipToEdges() {
        val lines = listOf(ReadLine("X", 95.0, Box(1, 1, 20, 15)),
            ReadLine("a b", 95.0, Box(61, 24, 80, 90), rotated = true))
        val words = locateWords(lines, 80, 90) { error("No profile needed") }
        assertEquals(2, words.last().start)
        val bars = CoverSelection(words, listOf(Span(0, 5, "person"))).bars()
        assertEquals(listOf(Box(0, 0, 26, 19), Box(55, 20, 80, 90)), bars.map { it.box })
    }

    @Test fun everyCoveredPixelIsOpaqueBlackAndEveryOtherPixelIsUntouched() {
        val bars = listOf(Box(0, 0, 5, 4), Box(4, 3, 10, 10))
        for (y in 0..9) {
            val row = IntArray(10) { it + 1 }
            paintBars(row, y, bars)
            for (x in row.indices) {
                val inside = (x < 5 && y < 4) || (x >= 4 && y >= 3)
                assertEquals(if (inside) 0xff000000.toInt() else x + 1, row[x])
            }
        }
    }

    @Test fun theLookStartsAndEndsSolid() {
        assertEquals(255, peekAlpha(0))
        assertEquals(255, peekAlpha(PEEK_MS))
        assertEquals(255, peekAlpha(PEEK_MS + 50))
        assertEquals(60, peekAlpha(500))
        assertEquals(60, peekAlpha(PEEK_MS - 500))
        for (ms in 0..PEEK_MS) assertEquals(peekAlpha(ms), peekAlpha(PEEK_MS - ms))
        for (ms in 1..500L) assertTrue(peekAlpha(ms) <= peekAlpha(ms - 1))
    }

    @Test fun countMessagesMatchEnglishResources() {
        val strings = DocumentBuilderFactory.newInstance().newDocumentBuilder()
            .parse(File("src/main/res/values/strings.xml")).getElementsByTagName("string")
        fun message(n: Int): String {
            val key = when (countText(n)) {
                CountText.NONE -> "nothing"
                CountText.ONE -> "one"
                CountText.MANY -> "many"
            }
            val node = (0 until strings.length).map { strings.item(it) }
                .single { it.attributes.getNamedItem("name").nodeValue == key }
            return node.textContent.format(java.util.Locale.US, n)
        }
        assertEquals("Found nothing private. Check it yourself.", message(0))
        assertEquals("1 private detail covered.\\nNo internet used.", message(1))
        assertEquals("7 private details covered.\\nNo internet used.", message(7))
    }

    @Test fun narrowGapNeverPaintsIntoTheFollowingWord() {
        val words = locateWords(listOf(line), 120, 36) { b ->
            Raster(b.width, b.height, IntArray(b.width * b.height) {
                val x = it % b.width + b.x0
                val y = it / b.width
                if (y in 3..16 && (x in 12..33 || x in 37..70 || x in 77..107)) -1 else 0xff000000.toInt()
            })
        }
        assertEquals(37, words.first().box.x1)
        assertEquals(34, words[1].box.x0)
        assertEquals(77, words[1].box.x1)
        assertEquals(71, words[2].box.x0)
    }

    @Test fun noContrastFallsBackToTheEstimatedSpace() {
        val words = locateWords(listOf(line), 120, 36) { b ->
            Raster(b.width, b.height, IntArray(b.width * b.height))
        }
        assertEquals(Box(30, 4, 79, 32), words[1].box)
    }
}
