package com.johnrocky.askphoto

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI

class ModelDownloadTest {
    @get:Rule val temporary = TemporaryFolder()

    @Test
    fun acceptsTheExactFile() = runBlocking {
        val file = temporary.newFile().apply { writeText("hello") }
        verifyModel(file, 5, HELLO_SHA256)
    }

    @Test
    fun rejectsWrongSizeBeforeReadingHash() = runBlocking {
        val file = temporary.newFile().apply { writeText("hell") }
        val failure = runCatching { verifyModel(file, 5, HELLO_SHA256) }.exceptionOrNull()
        assertTrue(failure is ModelIntegrityException)
        assertTrue(failure?.message.orEmpty().contains("size"))
    }

    @Test
    fun rejectsWrongHashAtTheRightSize() = runBlocking {
        val file = temporary.newFile().apply { writeText("hullo") }
        val failure = runCatching { verifyModel(file, 5, HELLO_SHA256) }.exceptionOrNull()
        assertTrue(failure is ModelIntegrityException)
        assertTrue(failure?.message.orEmpty().contains("SHA-256"))
    }

    @Test
    fun interruptedDownloadResumesAtTheSizeOnDisk() = runBlocking {
        val first = Response(200, "he")
        val resumed = Response(206, "llo", "bytes 2-4/5")
        val responses = ArrayDeque(listOf(first, resumed))
        val store = store { responses.removeFirst() }
        val failure = runCatching { store.download({}, {}) }.exceptionOrNull()
        assertTrue(failure is IOException)
        assertFalse(store.model.exists())

        val progress = mutableListOf<Int>()
        store.download(progress::add, {})
        assertEquals("bytes=2-", resumed.getRequestProperty("Range"))
        assertEquals(listOf(40, 100), progress)
        assertEquals("hello", store.model.readText())
        assertFalse(partial().exists())
    }

    @Test
    fun fullResponseToRangeRequestOverwritesThePartialFile() = runBlocking {
        partial().writeText("xx")
        val response = Response(200, "hello")
        val store = store { response }

        store.download({}, {})

        assertEquals("bytes=2-", response.getRequestProperty("Range"))
        assertEquals("hello", store.model.readText())
    }

    @Test
    fun wrongRangeAndWrongHashEachDiscardThePartialFile() = runBlocking {
        partial().writeText("he")
        val responses = ArrayDeque(listOf(Response(206, "llo", "bytes 1-3/5"), Response(200, "hullo")))
        val store = store { responses.removeFirst() }

        repeat(2) {
            assertTrue(runCatching { store.download({}, {}) }.exceptionOrNull() is ModelIntegrityException)
            assertFalse(store.model.exists())
            assertFalse(partial().exists())
        }
    }

    @Test
    fun completePartialFileIsVerifiedWithoutNetworkAccess() = runBlocking {
        partial().writeText("hello")
        val store = store { error("Unexpected network access") }

        store.download({}, {})

        assertEquals("hello", store.model.readText())
        assertFalse(partial().exists())
    }

    private fun store(response: () -> HttpURLConnection) =
        ModelDownload(temporary.root, 5, HELLO_SHA256, response)

    private fun partial() = File(temporary.root, "$MODEL_NAME.part")

    private class Response(
        private val status: Int,
        private val body: String,
        private val contentRange: String? = null,
    ) : HttpURLConnection(URI("https://example.test/model").toURL()) {
        override fun getResponseCode() = status
        override fun getHeaderField(name: String?) = if (name == "Content-Range") contentRange else null
        override fun getInputStream() = ByteArrayInputStream(body.toByteArray())
        override fun disconnect() = Unit
        override fun usingProxy() = false
        override fun connect() = Unit
    }

    private companion object {
        const val HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    }
}
