package io.github.johnrocky.followcrop

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ClipTest {
    @Test fun heldFinalPictureUsesSourceDuration() {
        assertEquals(10_000_000L, clipEndUs(Stop.END, 0, 3_960_000, 4_000_000, null, 10_000))
        assertEquals(5_000_000L, clipEndUs(Stop.END, 0, 2_960_000, 3_000_000, null, 5_000))
    }

    @Test fun minuteIsMeasuredFromTheTap() {
        for (stop in listOf(Stop.LIMIT, Stop.END)) {
            assertEquals(62_000_000L, clipEndUs(stop, 2_000_000, 60_960_000, 61_000_000, null, 75_000))
        }
        assertEquals(62_000_000L, clipEndUs(Stop.LIMIT, 2_000_000, null, 61_000_000, null, -1))
    }

    @Test fun manualSaveKeepsTheLastShownPicture() {
        assertEquals(4_080_000L, clipEndUs(Stop.SAVE, 0, 3_960_000, 4_000_000, 4_080_000, 10_000))
        assertEquals(4_040_000L, clipEndUs(Stop.SAVE, 0, 3_960_000, 4_000_000, null, 10_000))
        assertEquals(4_020_000L, clipEndUs(Stop.SAVE, 0, 3_960_000, 4_000_000, null, 4_020))
        assertEquals(60_000_000L, clipEndUs(Stop.SAVE, 0, null, 59_999_000, null, 70_000))
    }

    @Test fun unknownDurationFallsBackToFrameTimes() {
        assertEquals(4_040_000L, clipEndUs(Stop.END, 0, 3_960_000, 4_000_000, null, -1))
        assertEquals(41_667L, clipEndUs(Stop.END, 0, null, 0, null, 0))
        assertEquals(4_000_001L, clipEndUs(Stop.END, 0, null, 4_000_000, null, 4_000))
    }

    @Test fun heldPictureEndsOnPlayerClockWithoutAnotherFrame() {
        val point = Tap(0.5f, 0.4f, 2_000_000L, 0)
        val frames = listOf(Frame(point, 61_000_000L, true, Sample(61_000_000L, null), null))
        assertTrue(!saveEnabled(61_500_000, 61_000_000, 2_000_000))
        assertTrue(saveEnabled(61_500_000, 61_500_000, 2_000_000))
        assertTrue(!saveEnabled(0, 61_500_000, null))
        assertEquals(Tick.CHECKPOINT, point.tick(point, 61_000_000L, point.timeUs))
        assertEquals(Tick.WAIT, point.tick(point, 61_999_999L, 61_000_000L))
        assertEquals(Tick.LIMIT, point.tick(point, 62_000_000L, 61_000_000L))
        assertEquals(Tick.STOP_POLLING, point.tick(null, 62_000_000L, 61_000_000L))
        val retap = Tap(point.x, point.y, point.timeUs, 1)
        assertEquals(Tick.STOP_POLLING, point.tick(retap, 62_000_000L, 61_000_000L))
        val cut = makeClip(Stop.LIMIT, frames, 61_000_000L, 62_060_000L, 75_000, 0.3, Sound.KEEP)
        assertEquals(62_000_000L, cut.toUs)
    }

    @Test fun manualHoldUsesElapsedTimeButExcludesUnseenPictures() {
        val point = Tap(0.5f, 0.4f, 100, 0)
        val frames = listOf(100L, 40_100L, 200_100L).map {
            Frame(point, it, true, Sample(it, Box(0.1, 0.3, 0.2)), null)
        }
        fun cut(stop: Stop, position: Long, pictures: List<Frame> = frames) =
            makeClip(stop, pictures, 40_100L, position, 10_000, 0.3, Sound.KEEP)
        val early = cut(Stop.SAVE, 40_100L)
        assertEquals(100L, early.fromUs)
        assertEquals(200_100L, early.toUs)
        assertEquals(2, early.found)
        assertEquals(listOf(100L, 40_100L), early.samples.map { it.timeUs })
        assertEquals(3, cut(Stop.END, 10_000_000L).frames)
        assertEquals(10_000_000L, cut(Stop.END, 10_000_000L).toUs)
        assertEquals(200_100L, cut(Stop.SAVE, 500_000L).toUs)
        assertEquals(8_000_000L, clipEndUs(Stop.SAVE, 0, 3_960_000, 4_000_000, null, 10_000, 8_000_000))
        assertEquals(8_000_000L, clipEndUs(Stop.SAVE, 0, 3_960_000, 4_000_000, 9_000_000, 10_000, 8_000_000))
    }

    @Test fun minuteCapCannotBeUndoneByLastPictureClamp() {
        val point = Tap(0.5f, 0.4f, 100, 0)
        val frames = listOf(99L, LIMIT_US + 100).map {
            Frame(point, it, true, Sample(it, null), null)
        }
        val cut = makeClip(Stop.END, frames, 100, 70_000_000, 70_000, 0.3, Sound.NONE)
        assertEquals(listOf(Sample(100, null)), cut.samples)
        assertEquals(LIMIT_US + 100, cut.toUs)
        assertTrue(runCatching { clipEndUs(Stop.LIMIT, 0, null, LIMIT_US, null, 90_000) }.isFailure)
    }

    @Test fun audioPresenceAndSupportAreSeparate() {
        assertEquals(Sound.NONE, soundtrack(emptyList(), selected = false))
        assertEquals(Sound.ASK, soundtrack(listOf(false), selected = false))
        assertEquals(Sound.KEEP, soundtrack(listOf(true), selected = true))
        assertEquals(Sound.KEEP, soundtrack(listOf(false, true), selected = false))
        assertEquals(Sound.KEEP, soundtrack(emptyList(), selected = true))
        assertEquals(Sound.KEEP, soundtrack(emptyList(), false, Sound.KEEP))
        assertEquals(Sound.ASK, soundtrack(emptyList(), false, Sound.ASK))
    }

    @Test fun audioTableMustContainTimedNonemptySamples() {
        fun words(vararg ints: Int) = java.io.ByteArrayOutputStream().also { bytes ->
            java.io.DataOutputStream(bytes).use { out -> ints.forEach { out.writeInt(it) } }
        }.toByteArray()
        fun box(type: String, data: ByteArray) = words(8 + data.size) + type.encodeToByteArray() + data
        fun track(type: String, bytes: Int, duration: Int): ByteArray {
            val handler = box("hdlr", words(0, 0) + type.encodeToByteArray())
            val sizes = box("stsz", words(0, 0, 1, bytes))
            val times = box("stts", words(0, 1, 1, duration))
            val info = box("minf", box("stbl", sizes + times))
            return box("trak", box("mdia", handler + info))
        }
        val file = java.io.File.createTempFile("audio", ".mp4")
        try {
            fun inspect(size: Int, duration: Int): Boolean {
                val tracks = track("vide", 80, 10) + track("soun", size, duration)
                file.writeBytes(box("mdat", words(1)) + box("moov", tracks))
                return file.hasAudioSamples()
            }
            assertTrue(inspect(12, 1024))
            assertTrue(!inspect(0, 1024))
            assertTrue(!inspect(12, 0))
        } finally {
            file.delete()
        }
    }
}
