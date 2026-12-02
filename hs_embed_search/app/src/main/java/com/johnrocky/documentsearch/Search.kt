package com.johnrocky.documentsearch

import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject

data class SearchResult(val question: String, val hits: List<Hit>, val shared: Int, val total: Int,
    val skipped: List<Pair<Document, Int>>, val embedMs: Double, val rankMs: Double) {
    fun json(): JSONObject = JSONObject().apply {
        put("question", question)
        put("embedding_ms", embedMs)
        put("ranking_ms", rankMs)
        put("total_documents", total)
        put("documents_sharing_word", shared)
        put("skipped", JSONArray().apply {
            skipped.forEach { (doc, count) -> put(JSONObject().put("id", doc.id).put("tokens", count)) }
        })
        put("results", JSONArray().apply {
            hits.forEach { put(JSONObject().put("id", it.document.id).put("text", it.document.text).put("cosine", it.cosine)) }
        })
    }
}

fun search(question: String, all: List<Saved>, store: DocumentStore, embedder: TextEncoder): SearchResult {
    val indexed = mutableListOf<Pair<Document, FloatArray>>()
    val skipped = mutableListOf<Pair<Document, Int>>()
    for ((doc, cached, count) in all) {
        if (cached != null) {
            indexed += doc to cached
        } else if (count != null && count > 128) {
            skipped += doc to count
        } else {
            val ids = embedder.tokenizer.encode(doc.text)
            val vector = if (ids.size <= 128) embedder.embed(ids) else null
            store.cache(doc, ids.size, vector)
            if (vector == null) skipped += doc to ids.size else indexed += doc to vector
        }
    }
    val start = SystemClock.elapsedRealtimeNanos()
    val query = embedder.embed(embedder.tokenizer.encode(question))
    val embedded = SystemClock.elapsedRealtimeNanos()
    val hits = Ranking.rank(query, indexed)
    val ranked = SystemClock.elapsedRealtimeNanos()
    return SearchResult(question, hits, Ranking.sharedWordCount(question, all.map { it.doc }), all.size,
        skipped, (embedded - start) / 1e6, (ranked - embedded) / 1e6)
}
