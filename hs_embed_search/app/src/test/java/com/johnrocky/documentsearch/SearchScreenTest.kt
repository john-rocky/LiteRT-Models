package com.johnrocky.documentsearch

import android.app.AlertDialog
import android.content.Intent
import android.content.Context
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.Shadows.shadowOf
import org.robolectric.RobolectricTestRunner
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowAlertDialog
import java.io.File
import java.io.RandomAccessFile

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SearchScreenTest {
    private lateinit var controller: ActivityController<MainActivity>
    private lateinit var activity: MainActivity
    private val root: ViewGroup get() = activity.findViewById(android.R.id.content)

    @Before fun open() {
        controller = Robolectric.buildActivity(MainActivity::class.java).setup()
        activity = controller.get()
    }

    @After fun close() { controller.pause().stop().destroy() }

    private fun views(v: View): Sequence<View> = sequence {
        yield(v)
        if (v is ViewGroup) for (i in 0 until v.childCount) yieldAll(views(v.getChildAt(i)))
    }

    private fun button(text: String) = views(root).filterIsInstance<Button>().single { it.text == text }
    private fun shows(text: String, parent: View = root) =
        views(parent).filterIsInstance<TextView>().any { it.visibility == View.VISIBLE && text in it.text.toString() }

    @Test fun missingAndIncompleteFilesDisableSearch() {
        assertTrue(shows("tokenizer.json (missing)"))
        assertFalse(button("Search").isEnabled)
        val dir = File(activity.filesDir, "models").apply { mkdirs() }
        File(dir, "tokenizer.json").writeText("{}")
        controller.pause().resume()
        assertTrue(shows("tokenizer.json (incomplete)"))
        assertFalse(root.getChildAt(0).defaultFocusHighlightEnabled)
        assertTrue(root.getChildAt(0).isFocusableInTouchMode)
    }

    private fun installSizePlaceholders() {
        val dir = File(activity.filesDir, "models").apply { mkdirs() }
        for ((name, size) in mapOf("tokenizer.json" to 34363286L,
            "hs_embed_1_L64_fp16_int8emb.tflite" to 128340864L,
            "hs_embed_1_L128_fp16_int8emb.tflite" to 128554512L)) {
            RandomAccessFile(File(dir, name), "rw").use { it.setLength(size) }
        }
    }

    @Test fun emptyAndOversizedQuestionsShowMessagesBeforeInference() {
        installSizePlaceholders()
        File(activity.filesDir, "request.json").writeText("""{"name":"empty","question":""}""")
        controller.pause().resume()
        assertTrue(shows("Enter a question."))
        assertFalse(File(activity.filesDir, "request.json").exists())
        views(root).filterIsInstance<EditText>().single().setText("a".repeat(65537))
        button("Search").performClick()
        assertTrue(shows("Text is too long."))
    }

    @Test fun foregroundWarmRequestCommitsPngAndRankedJson() {
        installSizePlaceholders()
        // Substitute the native CPU invocation with the original Mac LiteRT vectors.
        val tokenizer = SearchTokenizer(File(requireNotNull(System.getProperty("search.tokenizer"))))
        fun fixture(name: String) = requireNotNull(javaClass.getResourceAsStream("/$name"))
        val cases = fixture("tokens.json").bufferedReader().use { com.google.gson.JsonParser.parseReader(it).asJsonArray }
        val order = fixture("ranking.json").bufferedReader().use {
            com.google.gson.JsonParser.parseReader(it).asJsonObject.getAsJsonArray("order")
        }
        val buffer = java.nio.ByteBuffer.wrap(fixture("vectors.f32").use { it.readBytes() })
            .order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val texts = cases.map { it.asJsonObject }.associate { it["id"].asString to it["text"].asString }
        val vectors = order.associate { id ->
            tokenizer.encode(texts.getValue(id.asString)).toList() to FloatArray(384).also { buffer.get(it) }
        }
        var calls = 0
        activity.engine = object : TextEncoder {
            override val tokenizer = tokenizer
            override fun embed(ids: IntArray): FloatArray {
                calls++
                return vectors.getValue(ids.toList())
            }
            override fun close() {}
        }
        val question = texts.getValue("D03a")
        val request = File(activity.filesDir, "request.json")
        val part = File(activity.filesDir, "request.part")
        part.writeText(org.json.JSONObject().put("name", "warm").put("question", question).toString())
        assertTrue(part.renameTo(request))
        controller.newIntent(Intent(activity, MainActivity::class.java))
        val runs = File(activity.filesDir, "runs")
        val json = File(runs, "warm.json")
        val deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(15)
        while (!json.isFile && System.nanoTime() < deadline) {
            shadowOf(Looper.getMainLooper()).idleFor(32, java.util.concurrent.TimeUnit.MILLISECONDS)
            Thread.sleep(10)
        }
        assertTrue("Expected warm.json; screen: " + views(root).filterIsInstance<TextView>().map { it.text }.toList(), json.isFile)
        val result = org.json.JSONObject(json.readText())
        val ranked = result.getJSONArray("results")
        assertEquals(question, result.getString("question"))
        assertEquals(30, ranked.length())
        assertEquals("J22", ranked.getJSONObject(0).getString("id"))
        assertEquals(31, calls)
        assertArrayEquals(byteArrayOf(-119, 80, 78, 71, 13, 10, 26, 10),
            File(runs, "warm.png").inputStream().use { it.readNBytes(8) })
        assertEquals(setOf("warm.json", "warm.png"), runs.list()!!.toSet())
        assertFalse(request.exists())
        println("warm: foreground newIntent, 31 fixture embeddings, 30 results, J22 first, PNG and JSON committed")
    }

    private fun luggage(words: Int) = List(words) { "luggage" }.joinToString(" ")

    private fun encoder(calls: MutableList<Int>): TextEncoder = object : TextEncoder {
        override val tokenizer = SearchTokenizer(File(requireNotNull(System.getProperty("search.tokenizer"))))
        override fun embed(ids: IntArray): FloatArray {
            calls += ids.size
            check(ids.size <= 128) { "Oversized text reached inference" }
            return FloatArray(384) { 1f }
        }
        override fun close() {}
    }

    private fun awaitUi(description: String, ready: () -> Boolean) {
        val deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(10)
        while (!ready() && System.nanoTime() < deadline) {
            shadowOf(Looper.getMainLooper()).idleFor(32, java.util.concurrent.TimeUnit.MILLISECONDS)
            Thread.sleep(10)
        }
        assertTrue(description, ready())
    }

    @Test fun documentBoundaryIncludesStartAndEndTokens() {
        val calls = mutableListOf<Int>()
        val engine = encoder(calls)
        val texts = (125..127).map { luggage(it) }
        val question = "Where?"
        val querySize = engine.tokenizer.encode(question).size
        DocumentStore(activity).use { store ->
            store.writableDatabase.delete("documents", null, null)
            texts.forEach { store.save(null, it) }
            assertEquals(listOf(127, 128, 129), texts.map { engine.tokenizer.encode(it).size })
            val first = search(question, store.all(), store, engine)
            assertEquals(texts.take(2), first.hits.map { it.document.text })
            assertEquals(listOf(texts.last() to 129), first.skipped.map { it.first.text to it.second })
            assertEquals(listOf(127, 128, querySize), calls)
            val saved = store.all()
            assertEquals(listOf(127, 128, 129), saved.map { it.tokenCount })
            assertEquals(listOf(true, true, false), saved.map { it.vector != null })
            calls.clear()
            val second = search(question, saved, store, engine)
            assertEquals(first.skipped, second.skipped)
            assertEquals(first.hits, second.hits)
            assertEquals(listOf(querySize), calls)
            println("Document boundary: 127 ranked, 128 ranked, 129 skipped with full text; cached search embedded only the question")
        }
    }

    @Test fun longNoteIsSavedIntactAndListedAsSkipped() {
        installSizePlaceholders()
        val calls = mutableListOf<Int>()
        activity.engine = encoder(calls)
        val note = luggage(145)
        button("Documents").performClick()
        button("Add document").performClick()
        val dialog = ShadowAlertDialog.getLatestAlertDialog()
        views(dialog.window!!.decorView).filterIsInstance<EditText>().single().setText(note)
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick()
        val saved = DocumentStore(activity).use { store -> store.all().single { it.doc.text == note }.doc }
        val request = File(activity.filesDir, "request.json")
        request.writeText("""{"name":"longdoc","question":"Where?"}""")
        controller.newIntent(Intent(activity, MainActivity::class.java))
        val json = File(activity.filesDir, "runs/longdoc.json")
        awaitUi("Expected committed longdoc result") { json.isFile }
        val result = org.json.JSONObject(json.readText())
        val skipped = result.getJSONArray("skipped")
        assertEquals(31, result.getInt("total_documents"))
        assertEquals(30, result.getJSONArray("results").length())
        assertEquals(1, skipped.length())
        assertEquals(saved.id, skipped.getJSONObject(0).getString("id"))
        assertEquals(147, skipped.getJSONObject(0).getInt("tokens"))
        assertTrue(shows("Over 128 tokens · edit to include in results"))
        assertTrue(shows(note.take(36) + "… (147 tokens)"))
        button("Documents").performClick()
        views(root).filterIsInstance<TextView>().single { it.contentDescription == "Edit document: $note" }.performClick()
        val editor = ShadowAlertDialog.getLatestAlertDialog().window!!.decorView
        assertEquals(note, views(editor).filterIsInstance<EditText>().single().text.toString())
    }

    @Test fun cancellingDeleteRetainsTheSelectedNote() {
        button("Documents").performClick()
        val before = DocumentStore(activity).use { it.all().map { row -> row.doc } }
        val row = views(root).filterIsInstance<TextView>().single { it.text == before.last().text }
        row.performClick()
        ShadowAlertDialog.getLatestAlertDialog().getButton(AlertDialog.BUTTON_NEUTRAL).performClick()
        shadowOf(Looper.getMainLooper()).idle()
        val confirmation = ShadowAlertDialog.getLatestAlertDialog()
        assertTrue(shows("Delete this saved document?", confirmation.window!!.decorView))
        confirmation.getButton(AlertDialog.BUTTON_NEGATIVE).performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertTrue(shows(before.last().text))
        assertEquals(before, DocumentStore(activity).use { it.all().map { saved -> saved.doc } })
    }

    @Test fun searchingAnEmptyLibraryShowsHowToAddANote() {
        installSizePlaceholders()
        DocumentStore(activity).use { it.writableDatabase.delete("documents", null, null) }
        controller.pause().resume()
        views(root).filterIsInstance<EditText>().single().setText("Where?")
        button("Search").performClick()
        awaitUi("Expected empty-library search message") {
            shows("No saved documents. Open Documents to add one.")
        }
        assertTrue(button("Search").isEnabled)
    }

    @Test fun blankSaveAndDeletingLastDocumentHaveVisibleFeedback() {
        button("Documents").performClick()
        // Arrange the empty-library case in this isolated test database only.
        activity.openOrCreateDatabase("documents.db", Context.MODE_PRIVATE, null).use {
            it.delete("documents", null, null)
        }
        button("Add document").performClick()
        val dialog = ShadowAlertDialog.getLatestAlertDialog()
        val dialogRoot = dialog.window!!.decorView
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick()
        assertTrue(shows("Enter some text.", dialogRoot))
        views(dialogRoot).filterIsInstance<EditText>().single().setText("Museum opens at ten")
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick()
        assertTrue(shows("Document saved."))
        views(root).filterIsInstance<TextView>().single { it.text == "Museum opens at ten" }.performClick()
        ShadowAlertDialog.getLatestAlertDialog().getButton(AlertDialog.BUTTON_NEUTRAL).performClick()
        shadowOf(Looper.getMainLooper()).idle()
        ShadowAlertDialog.getLatestAlertDialog().getButton(AlertDialog.BUTTON_POSITIVE).performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals(0, DocumentStore(activity).use { it.all().size })
        assertTrue(shows("0 saved documents"))
        assertTrue(shows("Document deleted."))
        assertTrue(shows("No saved documents."))
    }
}
