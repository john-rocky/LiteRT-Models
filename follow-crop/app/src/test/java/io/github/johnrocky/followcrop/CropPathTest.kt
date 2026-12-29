package io.github.johnrocky.followcrop

import kotlin.math.abs
import kotlin.math.roundToLong
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CropPathTest {
    private val crop = 0.31640625

    // The cat of the sample video, as the tracker saw it 15 times a second, and the two paths of the frame for it.
    private fun rows(name: String): List<List<String>> =
        checkNotNull(javaClass.getResourceAsStream("/cat.$name.csv"))
            .bufferedReader().use { it.readLines() }.drop(1).map { it.split(',') }

    private fun samples(mirrored: Boolean) = rows("boxes").map { row ->
        fun place(x: String) = if (mirrored) 1 - x.toDouble() else x.toDouble()
        val a = place(row[1])
        val b = place(row[2])
        val lean = row[4].toDouble()
        Sample((row[0].toInt() * 1e6 / 15).roundToLong(),
            Box(minOf(a, b), maxOf(a, b), place(row[3]), if (mirrored) -lean else lean))
    }

    // It comes closer until it is wider than the frame. The path is the same in a mirror.
    @Test fun matchesTheReferencePath() {
        for (mirrored in listOf(false, true)) {
            val path = finalPath(samples(mirrored), crop, 0, 5_000_000, 24)
            for (row in rows("final")) {
                val timeUs = (row[0].toDouble() * 1e6).roundToLong()
                val left = row[1].toDouble()
                assertEquals("at $timeUs", if (mirrored) 1 - crop - left else left, path.leftAt(timeUs), 0.002)
            }
        }
    }

    @Test fun matchesTheReferenceLivePath() {
        val live = LivePath(crop)
        samples(false).zip(rows("live")).forEach { (sample, row) ->
            assertEquals("at ${sample.timeUs}", row[1].toDouble(), live.update(sample), 0.002)
        }
    }

    @Test fun leansOnlyWhenTooWideAndTowardsTheLowerEnd() {
        // A bar of 40 rows whose right end hangs lower: columns 40 to 159 of 200.
        val counts = IntArray(200) { if (it in 40..159) 40 else 0 }
        val depths = LongArray(200) { if (it in 40..159) 40L * (60 + it / 2) else 0L }
        val lean = lean(counts, depths, 100.0, 0.2, 0.8, 0.5, crop)
        assertTrue(lean > 0.1 && 0.5 + lean <= 0.8 - crop / 4 + 1e-9)
        val back = lean(counts.reversedArray(), depths.reversedArray(), 100.0, 0.2, 0.8, 0.5, crop)
        assertEquals(-lean, back, 0.01)
        assertEquals(0.0, lean(counts, depths, 100.0, 0.4, 0.6, 0.5, crop), 0.0) // it fits easily
        val level = LongArray(200) { if (it in 40..159) 40L * 60 else 0L }
        assertEquals(0.0, lean(counts, level, 100.0, 0.2, 0.8, 0.5, crop), 1e-9)
    }

    @Test fun containsFittingSubjectEvenAtEdges() {
        val live = LivePath(crop)
        for (i in 0..80) {
            val x = i / 100.0
            val left = live.update(Sample(i * 41_667L, Box(x, x + 0.2, x + 0.04)))
            assertTrue(left in 0.0..(1 - crop))
            assertTrue(left <= x && left + crop >= x + 0.2 - 1e-9)
        }
    }

    @Test fun holdsStillAndLostSubjects() {
        val live = LivePath(crop)
        val subject = Box(0.6, 0.7, 0.65)
        val first = live.update(Sample(0, subject))
        for (i in 1..48) {
            assertEquals(first, live.update(Sample(i * 41_667L, subject.takeIf { i < 24 })), 0.0)
        }
    }

    @Test fun holdsStillWhenAWideSubjectDoes() {
        val live = LivePath(crop)
        val subject = Box(0.1, 0.9, 0.5, 0.3)
        val first = live.update(Sample(0, subject))
        for (i in 1..48) assertEquals(first, live.update(Sample(i * 41_667L, subject)), 1e-9)
    }

    // A slower phone tracks every second picture. The frame moves as if it had seen all of them.
    @Test fun glidesOverPicturesThatWereNotTracked() {
        val all = LivePath(crop)
        val half = LivePath(crop)
        for (i in 0..60) {
            val x = 0.1 + i * 0.008
            val sample = Sample(i * 33_333L, Box(x, x + 0.28, x + 0.12))
            val expected = all.update(sample)
            assertEquals(expected, if (i % 2 == 0) half.update(sample) else half.glide(sample.timeUs), if (i < 2) 0.01 else 0.002)
        }
    }

    @Test fun aSubjectThatOutgrowsTheFrameCausesNoJump() {
        val live = LivePath(crop)
        var left = live.update(Sample(0, Box(0.4, 0.6, 0.5)))
        for (i in 1..48) {
            val half = 0.1 + i * 0.005
            val next = live.update(Sample(i * 41_667L, Box(0.5 - half, 0.5 + half, 0.5, 0.0)))
            assertTrue(abs(next - left) <= 0.006)
            assertTrue(next >= minOf(0.5 - half, 0.5 + half - crop) - 1e-9 && next <= maxOf(0.5 - half, 0.5 + half - crop) + 1e-9)
            left = next
        }
    }

    @Test fun singlePlacementHoldsAcrossAGapAndAChangeOfAim() {
        val samples = listOf(
            Sample(0, Box(0.4, 0.55, 0.45)),
            Sample(200_000, null),
            Sample(800_000, Box(0.43, 0.58, 0.51))
        )
        val path = finalPath(samples, crop, 0, 1_000_000)
        val expected = 0.51 - 2 * crop / 3
        for (i in 0..30) assertEquals(expected, path.leftAt(i * 1_000_000L / 30), 1e-12)
    }

    @Test fun missingSamplesAndIrregularTimes() {
        val samples = listOf(
            Sample(0, Box(0.0, crop, 0.1)), Sample(100_000, null),
            Sample(400_000, Box(0.5, 0.5 + crop, 0.65)),
            Sample(600_000, Box(0.3, 0.3 + crop, 0.45))
        )
        val path = finalPath(samples, crop, 0, 700_000, 30)
        assertEquals(0.0, path.leftAt(50_000), 1e-6)
        assertEquals(0.45, path.leftAt(450_000), 1e-6)
        assertEquals(0.3, path.leftAt(700_000), 1e-6)
        assertEquals((1 - crop) / 2, finalPath(emptyList(), crop, 0, 1).leftAt(0), 0.0)
    }
}
