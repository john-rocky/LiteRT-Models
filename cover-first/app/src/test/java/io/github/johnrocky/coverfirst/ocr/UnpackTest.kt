package io.github.johnrocky.coverfirst.ocr

import java.io.File
import java.io.IOException
import java.io.InputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class UnpackTest {
    @get:Rule val folder = TemporaryFolder()
    private val files = listOf(
        PinnedFile("a.bin", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        PinnedFile("b.bin", 5, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
    )
    private val inside = mapOf("a.bin" to "abc", "b.bin" to "hello")
    private val opened = mutableListOf<String>()
    private fun open(name: String): InputStream = inside.getValue(name).byteInputStream().also { opened += name }

    @Test fun copiesEveryFileOnTheFirstStartAndNoneOnTheNext() {
        val dir = File(folder.root, "models")
        unpackModels(dir, files, ::open)
        assertEquals("abc", File(dir, "a.bin").readText())
        assertEquals("hello", File(dir, "b.bin").readText())
        opened.clear()
        unpackModels(dir, files, ::open)
        assertEquals(emptyList<String>(), opened)
        assertEquals(listOf("a.bin", "b.bin"), dir.list()!!.sorted())
    }

    @Test fun aCopyThatStoppedHalfwayIsMadeAgain() {
        val dir = folder.newFolder("models")
        val broken = object : InputStream() {
            private var left = 2
            override fun read(): Int = if (left-- > 0) 'h'.code else throw IOException("no space left")
        }
        try {
            unpackModels(dir, files) { if (it == "b.bin") broken else open(it) }
            fail("the broken copy went through")
        } catch (e: IOException) {
            assertEquals("no space left", e.message)
        }
        assertEquals(listOf("a.bin"), dir.list()!!.sorted())
        unpackModels(dir, files, ::open)
        assertEquals("hello", File(dir, "b.bin").readText())
        assertEquals(listOf("a.bin", "b.bin"), dir.list()!!.sorted())
    }

    @Test fun aFileThatIsNotThePublishedOneIsReplaced() {
        val dir = folder.newFolder("models")
        File(dir, "a.bin").writeText("abcdef")
        File(dir, "b.bin").writeText("jello")
        unpackModels(dir, files, ::open)
        assertEquals("abc", File(dir, "a.bin").readText())
        assertEquals("hello", File(dir, "b.bin").readText())
    }

    @Test fun shortAssetIsNeverPublishedAndStalePartIsReplaced() {
        val dir = folder.newFolder("models")
        val specs = listOf(PinnedFile("a.bin", 3))
        val part = File(dir, "a.bin.part")
        part.writeText("stopped")
        try {
            unpackModels(dir, specs) { "ab".byteInputStream() }
            fail("short asset was accepted")
        } catch (_: IllegalStateException) {
            assertEquals(emptyList<String>(), dir.list()!!.toList())
        }
        unpackModels(dir, specs, ::open)
        assertEquals("abc", File(dir, "a.bin").readText())
    }
}
