package io.github.johnrocky.coverfirst.ocr

import org.junit.Assert.*
import org.junit.Test

class MappingTest {
    @Test fun exactPhoneExampleAndLandscape() {
        assertEquals(listOf(Box(0, 0, 1080, 1290), Box(0, 1050, 1080, 2340)), tiles(1080, 2340))
        assertEquals(listOf(Box(0, 0, 1290, 1080), Box(1050, 0, 2340, 1080)), tiles(2340, 1080))
        assertEquals(listOf(Box(0, 0, 100, 120)), tiles(100, 120))
        assertEquals(listOf(Box(0, 0, 120, 100)), tiles(120, 100))
    }

    @Test fun spreadEvenlyWithEnoughOverlapAndMinimumCount() {
        for (w in 5..150) for (h in w..w * 8 step 13) {
            val boxes = tiles(w, h)
            assertEquals(0, boxes.first().y0)
            assertEquals(h, boxes.last().y1)
            assertTrue(boxes.all { it.width == w && 5 * it.height <= 6 * w })
            val overlaps = boxes.zipWithNext { a, b -> a.y1 - b.y0 }
            if (overlaps.isEmpty()) continue
            assertTrue(overlaps.max() - overlaps.min() <= 1)
            assertTrue(overlaps.min() * 5 >= w)
            val size = 6 * w / 5
            assertTrue(size + (boxes.size - 2) * (size - (w + 4) / 5) < h)
        }
    }

    @Test fun shiftBoxesAndCharactersAndKeepClosestDetectionEvenOnTie() {
        val lines = readTiles(2340, 1080) { tile ->
            fun local(x: Int, y: Int, text: String): ReadLine {
                val start = x - tile.x0
                return ReadLine(text, 93.0, Box(start, y, start + 40, y + 20),
                    listOf(Place(start, start + 15), Place(start + 15, start + 40)))
            }
            if (tile.x0 == 0) listOf(local(1150, 20, "AB"), local(1200, 0, "xx"))
            else listOf(local(1150, 20, "xx"), local(1200, 0, "CD"))
        }
        assertEquals(listOf("CD", "AB"), lines.map { it.text })
        assertEquals(Box(1200, 0, 1240, 20), lines.first().box)
        assertEquals(Place(1215, 1240), lines.first().places.last())
    }

    @Test fun cutLineLosesToWholeLineAndVerticalOffsetIsRestored() {
        val lines = readTiles(1080, 2340) {
            if (it.y0 == 0) listOf(ReadLine("cut", 99.0, Box(0, 1270, 90, 1290)))
            else listOf(ReadLine("whole", 70.0, Box(0, 220, 90, 260)))
        }
        assertEquals("whole", lines.single().text)
        assertEquals(1270, lines.single().box.y0)
    }

    @Test fun spacesAndWindowSeamsUseStepCentersBeforePadding() {
        val before = CtcResult("A B", 1.0, listOf(CtcChar("A", 1.0, 0), CtcChar(" ", 1.0, 1),
            CtcChar("B", 1.0, 3)), 8)
        val after = CtcResult("😀", 1.0, listOf(CtcChar("😀", 1.0, 1)), 8)
        val centers = windowCenters(before, InkPiece(0, 40, false), 80, 80, "") +
            windowCenters(after, InkPiece(40, 80, false), 80, 80, " ")
        val b = Box(100, 5, 180, 20)
        assertEquals(listOf(Place(100, 110), Place(110, 125), Place(125, 138),
            Place(138, 148), Place(148, 180), Place(148, 180)), characterPlaces(centers, b, false))
        assertEquals(List(6) { Place(100, 180) }, characterPlaces(centers, b, true))
    }

    @Test fun undoSquashAndMidWordSplitWithoutAnExtraSpace() {
        val ctc = CtcResult("z", 1.0, listOf(CtcChar("z", 1.0, 1)), 2)
        assertEquals(listOf(0.8), windowCenters(ctc, InkPiece(300, 1500, true), 960, 1500, ""))
    }
}
