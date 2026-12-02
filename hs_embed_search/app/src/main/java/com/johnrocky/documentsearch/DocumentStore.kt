package com.johnrocky.documentsearch

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

data class Saved(val doc: Document, val vector: FloatArray?, val tokenCount: Int?)

class DocumentStore(private val context: Context) :
    SQLiteOpenHelper(context, "documents.db", null, 1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE documents (id TEXT UNIQUE NOT NULL, body TEXT NOT NULL, vector BLOB, tokens INTEGER)")
        context.assets.open("documents.tsv").bufferedReader().useLines { lines ->
            lines.forEach { line ->
                val (id, body) = line.split('\t', limit = 2)
                db.execSQL("INSERT INTO documents(id, body) VALUES (?, ?)", arrayOf(id, body))
            }
        }
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) =
        error("Unknown document database version $oldVersion")

    fun all(): List<Saved> = readableDatabase.rawQuery(
        "SELECT id, body, vector, tokens FROM documents ORDER BY rowid", null
    ).use { c ->
        buildList {
            while (c.moveToNext()) {
                val vector = if (c.isNull(2)) null else {
                    val buffer = ByteBuffer.wrap(c.getBlob(2)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    FloatArray(buffer.remaining()).also { buffer.get(it) }
                }
                add(Saved(Document(c.getString(0), c.getString(1)), vector, if (c.isNull(3)) null else c.getInt(3)))
            }
        }
    }

    fun save(original: Document?, body: String) {
        require(body.isNotBlank())
        if (body == original?.text) return
        val values = ContentValues().apply {
            put("body", body)
            putNull("tokens")
            putNull("vector")
        }
        if (original != null) writableDatabase.update("documents", values, "id=?", arrayOf(original.id))
        else {
            values.put("id", UUID.randomUUID().toString())
            writableDatabase.insertOrThrow("documents", null, values)
        }
    }

    fun delete(document: Document) {
        writableDatabase.delete("documents", "id=?", arrayOf(document.id))
    }

    fun cache(doc: Document, count: Int, vector: FloatArray?) {
        val values = ContentValues().apply {
            put("tokens", count)
            if (vector != null) {
                val bytes = ByteBuffer.allocate(vector.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                bytes.asFloatBuffer().put(vector)
                put("vector", bytes.array())
            }
        }
        writableDatabase.update("documents", values, "id=? AND body=?", arrayOf(doc.id, doc.text))
    }
}
