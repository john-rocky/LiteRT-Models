package io.github.johnrocky.whosaidwhat

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import org.json.JSONTokener
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING

class Store(private val folder: File) {
    init {
        folder.mkdirs()
    }

    fun save(t: Transcript) {
        val names = JSONObject()
        for ((who, name) in t.names) names.put(who.toString(), name)
        val words = JSONArray()
        for (word in t.words) words.put(JSONArray().put(word.text).put(word.start.toDouble()).put(word.end.toDouble()).put(word.who))
        val json = JSONObject().put("title", t.title).put("made", t.made).put("seconds", t.seconds.toDouble())
            .put("names", names).put("words", words)
        t.pieces?.let { pieces ->
            val spans = JSONArray()
            for (p in pieces) spans.put(JSONArray().put(p.start.toDouble()).put(p.end.toDouble()).put(p.who))
            json.put("pieces", spans)
        }
        val part = File.createTempFile("transcript-", ".part", folder)
        try {
            part.writeText(json.toString())
            Files.move(part.toPath(), jsonOf(t.id).toPath(), ATOMIC_MOVE, REPLACE_EXISTING)
        } finally {
            part.delete()
        }
    }

    fun load(id: String): Transcript? {
        try {
            val input = JSONTokener(jsonOf(id).readText())
            val json = JSONObject(input)
            if (input.nextClean() != '\u0000') return null
            val names = mutableMapOf<Int, String>()
            val storedNames = json.getJSONObject("names")
            for (key in storedNames.keys()) names[key.toIntOrNull() ?: return null] = storedNames.getString(key)
            val storedWords = json.getJSONArray("words")
            val words = List(storedWords.length()) { i ->
                val word = storedWords.getJSONArray(i)
                Word(word.getString(0), word.getDouble(1).toFloat(), word.getDouble(2).toFloat(), word.getInt(3))
            }
            val pieces = json.optJSONArray("pieces")?.let { spans ->
                List(spans.length()) { i ->
                    val p = spans.getJSONArray(i)
                    VoicePiece(p.getDouble(0).toFloat(), p.getDouble(1).toFloat(), p.getInt(2))
                }
            }
            return Transcript(id, json.getString("title"), json.getLong("made"), json.getDouble("seconds").toFloat(), words, names, pieces)
        } catch (_: IOException) {
            return null
        } catch (_: JSONException) {
            return null
        }
    }

    fun all(): List<Transcript> = folder.listFiles().orEmpty()
        .filter { it.isFile && it.extension == "json" }
        .mapNotNull { load(it.nameWithoutExtension) }
        .sortedByDescending { it.made }

    fun delete(id: String) {
        jsonOf(id).delete()
        soundOf(id).delete()
    }

    /** Takes away what work left behind that did not come to its end: a sound without its text, and half files. True if there was any. Not while work goes on. */
    fun clean(): Boolean {
        val left = folder.listFiles { file -> file.extension == "part" || file.extension == "wav" && !jsonOf(file.nameWithoutExtension).exists() }.orEmpty()
        for (file in left) file.delete()
        return left.isNotEmpty()
    }

    fun soundOf(id: String): File = File(folder, "$id.wav")

    fun newId(): String = synchronized(Companion) {
        var time = maxOf(System.currentTimeMillis(), lastId + 1)
        var id = time.toString()
        while (jsonOf(id).exists() || soundOf(id).exists() || File(folder, "$id.wav.part").exists()) {
            id = (++time).toString()
        }
        lastId = time
        id
    }

    private fun jsonOf(id: String): File = File(folder, "$id.json")

    private companion object {
        var lastId = 0L
    }
}
