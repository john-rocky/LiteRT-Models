package io.github.johnrocky.coverfirst

import io.github.johnrocky.coverfirst.find.ScoredSpan
import io.github.johnrocky.coverfirst.find.Span
import io.github.johnrocky.coverfirst.gliner.GlinerDecoder
import org.junit.Assert.*
import org.junit.Test

class TextModelsTest {
    @Test fun signatureAndMaskDependOnRealLengthEvenWithARealZero() {
        val short = padded(intArrayOf(3, 0, 9))
        assertEquals("pii_128", short.signature)
        assertArrayEquals(intArrayOf(3, 0, 9).copyOf(128), short.ids)
        assertArrayEquals(intArrayOf(1, 1, 1).copyOf(128), short.mask)
        assertEquals("pii_128", padded(IntArray(128)).signature)
        assertEquals("pii_512", padded(IntArray(129)).signature)
        assertEquals(512, padded(IntArray(512)).mask.sum())
    }

    @Test fun argmaxIncludesLastClassAndIgnoresPadding() {
        val output = FloatArray(128 * 161) { -10f }
        output[160] = -1f
        output[161 + 45] = 2f
        output[161 + 46] = 2f
        assertArrayEquals(intArrayOf(160, 45, 0), argmax(output, 3))
    }

    @Test fun fitsAtLineEndsAndFallsBackToWholeCodePoints() {
        val text = "AA\nBB\nCC\n😀😀😀😀😀"
        val parts = splitText(text) { it.length <= 5 }
        assertEquals(listOf(Part(0, "AA\nBB"), Part(6, "CC"), Part(9, "😀😀"),
            Part(13, "😀😀"), Part(17, "😀")), parts)
        for (part in parts) assertTrue(text.startsWith(part.text, part.start))
    }

    @Test fun convertsCodePointsAndSkipsOtherLabels() {
        val part = Part(10, "😀 Maya chen")
        assertEquals(ScoredSpan(13, 17, 0.9f), person(part, GlinerDecoder.Span("person", "Maya", 2, 6, 0.9f)))
        assertNull(person(part, GlinerDecoder.Span("location", "Maya", 2, 6, 1f)))
    }

    @Test fun independentModelWindowsClipPersonsAtBothEdges() {
        val part = Part(8, "0123456789")
        val spans = listOf(Span(0, 8, "person"), Span(6, 10, "person"), Span(11, 14, "person"),
            Span(15, 20, "person"), Span(18, 22, "person"))
        assertEquals(listOf(Span(0, 2, "person"), Span(3, 6, "person"), Span(7, 10, "person")),
            part.localPersons(spans))
    }

    @Test fun longDocumentFitsEveryPartAndPreservesSourceOffsets() {
        val text = List(93) { "record $it about a delivery" }.joinToString("\n")
        val parts = splitText(text) { it.length <= 480 }
        assertTrue(parts.size > 1)
        assertEquals(text, parts.joinToString("\n") { it.text })
        for (part in parts) {
            assertTrue(part.text.length <= 480)
            assertTrue(text.startsWith(part.text, part.start))
        }
    }
}
