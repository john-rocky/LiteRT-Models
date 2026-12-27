package io.github.johnrocky.whosaidwhat

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class SoundTest {
    @get:Rule val folder = TemporaryFolder()
    private val samples = shortArrayOf(-32768, -16384, 0, 16384, 32767)

    @Test
    fun skipsListAndItsPadding() {
        for (extensible in listOf(false, true)) {
            Sound(wav(extensible = extensible)).use { sound ->
                assertEquals(samples.size.toLong(), sound.samples)
                assertEquals(samples.size / 16000f, sound.seconds, 0f)
                val read = ShortArray(2)
                assertEquals(2, sound.readShorts(1, read, 2))
                assertArrayEquals(shortArrayOf(-16384, 0), read)
            }
        }
    }

    @Test
    fun unknownDataSizesReadToEnd() {
        for (size in listOf(-1, 0)) {
            Sound(wav(dataSize = size)).use { sound ->
                val read = ShortArray(samples.size)
                assertEquals(samples.size, sound.readShorts(0, read, read.size))
                assertArrayEquals(samples, read)
            }
        }
    }

    @Test
    fun padsOutsideFileAndKeepsSamplesInPlace() {
        Sound(wav()).use { sound ->
            val read = FloatArray(10) { 0.25f }
            sound.read(-2, read, 9)
            assertArrayEquals(floatArrayOf(0f, 0f, -1f, -0.5f, 0f, 0.5f, 32767 / 32768f, 0f, 0f, 0.25f), read, 0f)
            val shorts = ShortArray(3)
            assertEquals(1, sound.readShorts(4, shorts, 3))
            assertArrayEquals(shortArrayOf(32767, 0, 0), shorts)
            assertEquals(2, sound.readShorts(-1, shorts, 3))
            assertArrayEquals(shortArrayOf(0, -32768, -16384), shorts)
        }
    }

    @Test
    fun refusesStereo() {
        assertThrows(IllegalArgumentException::class.java) { Sound(wav(channels = 2)).close() }
    }

    @Test
    fun refusesTruncatedAudio() {
        assertThrows(IllegalArgumentException::class.java) { Sound(wav(dataSize = 12)).close() }
    }

    @Test
    fun waveformTakesAbsolutePeaksAndNormalizes() {
        Sound(wav()).use { sound ->
            assertArrayEquals(floatArrayOf(1f, 32767 / 32768f), sound.peaks(2), 0f)
            assertArrayEquals(floatArrayOf(1f, 0.5f, 0f, 0.5f, 32767 / 32768f), sound.peaks(5), 0f)
        }
    }

    @Test
    fun waveformKeepsPeaksBetweenTheOldSampleWindows() {
        val pcm = ShortArray(400_000).apply { this[401] = -32768 }
        Sound(wav(pcm = pcm)).use { sound ->
            assertArrayEquals(floatArrayOf(1f, 0f), sound.peaks(2), 0f)
        }
    }

    @Test
    fun twoPeopleInTheSameFineBinOnlyGetTheirOwnPeaks() {
        val pcm = ShortArray(160 * 32 * 16).apply {
            this[2] = 8192
            this[7] = -16384
            this[12] = -32768
        }
        Sound(wav(pcm = pcm)).use { sound ->
            val wave = sound.waveform { false }
            val rows = sound.waveRows(wave, listOf(
                VoicePiece(0f, 5 / 16000f, 0),
                VoicePiece(5 / 16000f, 10 / 16000f, 1),
            )) { false }
            assertEquals(1f, wave.bars[0], 0f)
            assertEquals(0.25f, rows.getValue(0)[0], 0f)
            assertEquals(0.5f, rows.getValue(1)[0], 0f)
            assertEquals(0f, rows.getValue(1)[1], 0f)
        }
    }

    private fun wav(channels: Int = 1, extensible: Boolean = false, pcm: ShortArray = samples, dataSize: Int = pcm.size * 2): File {
        val extra = if (extensible) 24 else 0
        val encoding = if (extensible) 0xFFFE else 1
        val bytes = ByteBuffer.allocate(58 + extra + pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        bytes.put("RIFF".toByteArray()).putInt(bytes.capacity() - 8).put("WAVEfmt ".toByteArray())
        bytes.putInt(16 + extra).putShort(encoding.toShort()).putShort(channels.toShort()).putInt(16000)
        bytes.putInt(32000 * channels).putShort((2 * channels).toShort()).putShort(16)
        if (extensible) {
            bytes.putShort(22).putShort(16).putInt(4)
            bytes.putInt(1).putShort(0).putShort(0x10).put(byteArrayOf(0x80.toByte(), 0, 0, 0xAA.toByte(), 0, 0x38, 0x9B.toByte(), 0x71))
        }
        bytes.put("LIST".toByteArray()).putInt(5).put("INFOx".toByteArray()).put(0)
        bytes.put("data".toByteArray()).putInt(dataSize)
        for (sample in pcm) bytes.putShort(sample)
        return folder.newFile().also { it.writeBytes(bytes.array()) }
    }
}
