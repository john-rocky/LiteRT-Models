package com.johnrocky.askphoto

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.Locale

class AnswerTimingTest {
    @Test
    fun roundsBothMeasurementsToOneDecimalPlace() {
        assertEquals(
            "First word in 1.2 s · answered in 3.7 s · on this phone (CPU)",
            timingLine(1_234, 3_672),
        )
    }

    @Test
    fun englishLineKeepsDecimalPointsWithACommaDecimalLocale() {
        val original = Locale.getDefault()
        try {
            Locale.setDefault(Locale.FRANCE)
            assertEquals(
                "First word in 0.0 s · answered in 2.0 s · on this phone (CPU)",
                timingLine(2, 2_000),
            )
        } finally {
            Locale.setDefault(original)
        }
    }
}
