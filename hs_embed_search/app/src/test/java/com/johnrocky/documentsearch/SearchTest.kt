package com.johnrocky.documentsearch

import com.google.gson.JsonArray
import com.google.gson.JsonParser
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

class SearchTest {
    private fun resource(name: String) = requireNotNull(javaClass.getResourceAsStream("/$name"))
    private fun json(name: String) = resource(name).bufferedReader().use { JsonParser.parseReader(it) }
    private val documents = File(requireNotNull(System.getProperty("search.examples"))).readLines().map {
        val (id, text) = it.split('\t', limit = 2)
        Document(id, text)
    }
    @Test fun publisherTokenIds() {
        val tokenizer = SearchTokenizer(File(requireNotNull(System.getProperty("search.tokenizer"))))
        val examples = json("tokens.json").asJsonArray
        assertEquals(59, examples.size())
        val bundled = documents.associate { it.id to it.text }
        assertEquals(30, bundled.size)
        val seen = mutableSetOf<String>()
        for (item in examples) {
            val row = item.asJsonObject
            val id = row["id"].asString
            val text = row["text"].asString
            assertTrue(seen.add(id))
            if (id in bundled) assertEquals(bundled.getValue(id), text)
            val actual = tokenizer.encode(text)
            assertArrayEquals(id, row.getAsJsonArray("ids").ints(), actual)
            println("tokenizer $id ids=${actual.joinToString(",")}")
        }
        assertTrue(seen.containsAll(bundled.keys))
        for (item in json("extra_tokens.json").asJsonArray) {
            val row = item.asJsonObject
            assertArrayEquals(row["text"].asString, row.getAsJsonArray("ids").ints(), tokenizer.encode(row["text"].asString))
        }
    }
    private fun JsonArray.ints() = map { it.asInt }.toIntArray()

    @Test fun japaneseCorpusRankings() {
        val golden = json("ranking.json").asJsonObject
        val order = golden.getAsJsonArray("order").map { it.asString }
        val raw = resource("vectors.f32").use { it.readBytes() }
        val sha = MessageDigest.getInstance("SHA-256").digest(raw).joinToString("") { "%02x".format(it) }
        assertEquals("0b381bf62f62e7c426374986bf4c54501795d6c6f5bd7ea579a72e7497406bad", sha)
        assertEquals(49 * 384 * 4, raw.size)
        val floats = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val vectors = order.associateWith { FloatArray(384).also { v -> floats.get(v) } }
        val candidates = documents.map { it to vectors.getValue(it.id) }
        val questions = golden.getAsJsonArray("questions")
        assertEquals(19, questions.size())
        assertEquals(30, candidates.size)
        for (item in questions) {
            val q = item.asJsonObject
            val id = q["id"].asString
            val expected = q.getAsJsonArray("E").map { it.asJsonObject }
            val scores = expected.associate { it["id"].asString to it["cosine"].asDouble }
            val hits = Ranking.rank(vectors.getValue(id), candidates)
            assertEquals(id, expected.first()["id"].asString, hits.first().document.id)
            val maxError = hits.maxOf { abs(it.cosine - scores.getValue(it.document.id)) }
            println("rank $id first=${hits.first().document.id} cosine=${hits.first().cosine} " +
                "min=${hits.last().cosine} max_abs_error=$maxError finite=${hits.count { it.cosine.isFinite() }}")
        }
    }

    @Test fun sharedWords() {
        val cases = json("word_pairs.json").asJsonArray
        assertEquals(29, cases.size())
        for (item in cases) {
            val pair = item.asJsonObject
            val id = pair["id"].asString
            val count = Ranking.sharedWordCount(pair["question"].asString,
                listOf(Document(id, pair["document"].asString)))
            assertEquals(id, 0, count)
            println("overlap $id documents=$count")
        }
        val docs = listOf(Document("1", "Ｇａｔｅ ７ gate"), Document("2", "GATE"), Document("3", "gates"))
        assertEquals(2, Ranking.sharedWordCount("gate 7", docs))
    }

    @Test fun fixedWindowBoundariesAndStableTies() {
        assertEquals(64, windowFor(64))
        assertEquals(128, windowFor(65))
        assertEquals(128, windowFor(128))
        assertEquals(129, assertThrows(TextTooLong::class.java) { windowFor(129) }.tokens)
        val v = FloatArray(384) { 1f }
        val docs = listOf(Document("z", "first"), Document("a", "second"))
        assertEquals(docs, Ranking.rank(v, docs.map { it to v }).map { it.document })
    }
}
