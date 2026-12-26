package io.github.johnrocky.textfinder.ocr

import org.junit.Assert.*
import org.junit.Test

class DbTest {
    private val w = 32
    private val h = 24

    private fun fill(map: FloatArray, x0: Int, y0: Int, x1: Int, y1: Int, p: Float = .9f) {
        for (y in y0..y1) for (x in x0..x1) map[y * w + x] = p
    }

    @Test fun oneBoxHasExpectedUnclipAndScore() {
        val map = FloatArray(w * h)
        fill(map, 5, 6, 15, 10)
        val b = dbPostprocess(map, w, h).single()
        val d = 10.0 * 4 * 1.4 / (2 * (10 + 4))
        assertEquals(.9f.toDouble(), b.score, 1e-12)
        val expected = listOf(Point(5 - d, 6 - d), Point(15 + d, 6 - d),
            Point(15 + d, 10 + d), Point(5 - d, 10 + d))
        for (i in expected.indices) {
            assertEquals(expected[i].x, b.quad[i].x, 1e-12)
            assertEquals(expected[i].y, b.quad[i].y, 1e-12)
        }
    }

    @Test fun twoBoxesInScanOrder() {
        val map = FloatArray(w * h)
        fill(map, 17, 3, 25, 7)
        fill(map, 4, 14, 14, 18)
        val boxes = dbPostprocess(map, w, h)
        assertEquals(2, boxes.size)
        assertTrue(boxes[0].quad[0].x > boxes[1].quad[0].x)
        assertTrue(boxes[0].quad[0].y < boxes[1].quad[0].y)
    }

    @Test fun undersizedAndLowScoreBoxesAreDropped() {
        val map = FloatArray(w * h)
        fill(map, 3, 3, 13, 5) // geometric height 2 < 3
        fill(map, 16, 10, 28, 16, .3f) // above bitmap threshold, below box threshold
        assertTrue(dbPostprocess(map, w, h).isEmpty())
    }

    @Test fun readingOrderGroupsByCenterThenSortsLeftToRight() {
        val right = ReadLine("right", 90.0, Box(20, 2, 30, 12))
        val left = ReadLine("left", 91.0, Box(1, 4, 15, 14))
        val bottom = ReadLine("bottom", 92.0, Box(0, 20, 25, 30))
        val lines = readingOrder(listOf(bottom, right, left))
        assertEquals(listOf(left, right, bottom), lines)
        assertEquals("left\nright\nbottom\n", Page(lines, 0.0, 0.0).text)
    }
}
