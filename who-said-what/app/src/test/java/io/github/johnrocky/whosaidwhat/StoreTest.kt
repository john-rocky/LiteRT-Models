package io.github.johnrocky.whosaidwhat

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class StoreTest {
    @get:Rule val folder = TemporaryFolder()

    @Test
    fun roundTripsNamesAndOddCharacters() {
        val store = Store(folder.root)
        val record = Transcript(store.newId(), "Team \"雪\"\n📎", 1234567890123, 6.25f,
            listOf(Word("yes\\no\t🙂", 0.125f, 0.25f, 3)), mapOf(0 to "Mia", 3 to "Éva\n李"),
            listOf(VoicePiece(0.1f, 0.3f, 3)))
        store.save(record)
        val saved = requireNotNull(store.load(record.id))
        assertEquals(record.id, saved.id)
        assertEquals(record.title, saved.title)
        assertEquals(record.made, saved.made)
        assertEquals(record.seconds, saved.seconds, 0f)
        assertEquals(record.names, saved.names)
        assertEquals(record.pieces, saved.pieces)
        assertEquals(1, saved.words.size)
        val word = saved.words.single()
        assertEquals("yes\\no\t🙂", word.text)
        assertEquals(0.125f, word.start, 0f)
        assertEquals(0.25f, word.end, 0f)
        assertEquals(3, word.who)
    }

    @Test
    fun listsNewestFirstAndSkipsBrokenFiles() {
        val store = Store(folder.root)
        store.save(Transcript("a", "Newest", 3, 0f, emptyList(), emptyMap()))
        store.save(Transcript("z", "Oldest", 1, 0f, emptyList(), emptyMap()))
        store.save(Transcript("b", "Middle", 2, 0f, emptyList(), emptyMap()))
        folder.newFile("broken.json").writeText("{\"title\":")
        val saved = File(folder.root, "b.json").readText()
        folder.newFile("trailing.json").writeText(saved + "x")
        assertNull(store.load("broken"))
        assertNull(store.load("trailing"))
        assertEquals(listOf("a", "b", "z"), store.all().map { it.id })
        assertNull(store.load("a")?.pieces)
    }

    @Test
    fun cleanKeepsOnlyWhatCameToItsEnd() {
        val store = Store(folder.root)
        store.save(Transcript("1", "Meeting", 1, 0f, emptyList(), emptyMap()))
        for (name in listOf("1.wav", "2.wav", "3.wav.part", "transcript-4.part")) folder.newFile(name)
        assertTrue(store.clean())
        assertEquals(setOf("1.json", "1.wav"), folder.root.list()!!.toSet())
        assertFalse(store.clean())
    }

    @Test
    fun deleteRemovesBothFiles() {
        val store = Store(folder.root)
        val id = store.newId()
        store.save(Transcript(id, "Meeting", 1, 0f, emptyList(), emptyMap()))
        store.soundOf(id).writeBytes(byteArrayOf(0, 1))
        store.delete(id)
        assertFalse(File(folder.root, "$id.json").exists())
        assertFalse(store.soundOf(id).exists())
    }
}
