package io.github.johnrocky.whosaidwhat

import io.github.johnrocky.whosaidwhat.people.Activity
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

class WorkTest {
    @get:Rule val folder = TemporaryFolder()
    private val callbacks = LinkedBlockingQueue<() -> Unit>()
    private val models = CountDownLatch(1)
    private val events = mutableListOf<String>()
    private var sound: Sound? = null
    private var done = false
    private var stopped = false

    @Test
    fun opensSoundThenWaitsForGoBeforePeopleAndWords() {
        val work = start()
        try {
            until { sound != null }
            assertEquals(listOf("sound"), events)
            assertFalse(models.await(100, TimeUnit.MILLISECONDS))
            events += "go"
            work.go()
            until { done }
            assertEquals(listOf("sound", "go", "people", "words"), events)
            assertEquals(setOf("sound", "people"), work.times.keys)
        } finally {
            work.stop()
            sound?.close()
        }
    }

    @Test
    fun stopWhileWaitingRemovesDecodedSound() {
        val work = start()
        try {
            until { sound != null }
            assertTrue(sound!!.file.exists())
            work.stop()
            until { stopped }
            assertEquals(1L, models.count)
            assertTrue(folder.root.list()!!.isEmpty())
        } finally {
            work.stop()
        }
    }

    private fun start(): Work = Work(
        "Recording",
        Store(folder.root),
        object : Work.Listener {
            override fun onStep(step: Work.Step, part: Float) = Unit
            override fun onSound(sound: Sound, wave: Waveform) {
                this@WorkTest.sound = sound
                events += "sound"
            }
            override fun onPeople(pieces: List<VoicePiece>, bars: Map<Int, FloatArray>) { events += "people" }
            override fun onWords(words: List<Word>) { events += "words" }
            override fun onDone(transcript: Transcript) { done = true }
            override fun onStopped(problem: String?) {
                assertNull(problem)
                stopped = true
            }
        },
        { callbacks.add(it) },
        { file, _, _ -> wav(file) },
        { _, _ ->
            models.countDown()
            Activity(0, ByteArray(0))
        },
        { _, _, _ -> listOf(Word("Hello", 0f, 0.1f, 0)) },
    )

    private fun until(done: () -> Boolean) {
        while (!done()) {
            val callback = callbacks.poll(5, TimeUnit.SECONDS)
            assertNotNull("Worker callback timed out", callback)
            callback!!()
        }
    }

    private fun wav(file: File): Sound {
        val bytes = ByteBuffer.allocate(46).order(ByteOrder.LITTLE_ENDIAN)
        bytes.put("RIFF".toByteArray()).putInt(38).put("WAVEfmt ".toByteArray())
        bytes.putInt(16).putShort(1).putShort(1).putInt(16000).putInt(32000).putShort(2).putShort(16)
        bytes.put("data".toByteArray()).putInt(2).putShort(0)
        file.writeBytes(bytes.array())
        return Sound(file)
    }
}
