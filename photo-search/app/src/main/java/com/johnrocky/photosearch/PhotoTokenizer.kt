package com.johnrocky.photosearch

import com.google.gson.JsonParser
import com.google.gson.stream.JsonReader
import java.io.File
import java.util.PriorityQueue

/** Byte-level BPE for the pinned Mistral tokenizer. */
class PhotoTokenizer(file: File) {
    private val vocab = HashMap<String, Int>(350_000)

    private data class Merge(val rank: Int, val token: Int)

    private val merges = HashMap<Long, Merge>(790_000)

    private data class Added(val text: String, val id: Int, val stripLeft: Boolean)

    private val added = mutableListOf<Added>()
    private val addedByFirst: Map<Char, List<Added>>
    private lateinit var split: Regex
    private val alphabet = CharArray(256)

    init {
        // Stream the half-million merge rules. Only the lookup tables survive loading.
        file.bufferedReader().use { source ->
            JsonReader(source).use { json ->
                json.beginObject()
                while (json.hasNext()) when (json.nextName()) {
                    "added_tokens" -> {
                        json.beginArray()
                        while (json.hasNext()) {
                            val item = JsonParser.parseReader(json).asJsonObject
                            added +=
                                Added(
                                    item["content"].asString,
                                    item["id"].asInt,
                                    item["lstrip"].asBoolean,
                                )
                        }
                        json.endArray()
                    }
                    "pre_tokenizer" -> {
                        val sequence =
                            JsonParser.parseReader(json).asJsonObject["pretokenizers"].asJsonArray
                        split =
                            Regex(
                                sequence[0].asJsonObject["pattern"].asJsonObject["Regex"].asString
                            )
                    }
                    "model" -> readModel(json)
                    else -> json.skipValue()
                }
                json.endObject()
            }
        }
        addedByFirst = added.sortedByDescending { it.text.length }.groupBy { it.text.first() }
        var extension = 256
        for (b in alphabet.indices) {
            alphabet[b] =
                if (b in 33..126 || b in 161..172 || b in 174..255) b.toChar()
                else (extension++).toChar()
        }
    }

    private fun key(left: Int, right: Int) = (left.toLong() shl 32) or right.toLong()

    private fun readModel(json: JsonReader) {
        json.beginObject()
        while (json.hasNext()) when (json.nextName()) {
            "vocab" -> {
                json.beginObject()
                while (json.hasNext()) vocab[json.nextName()] = json.nextInt()
                json.endObject()
            }
            "merges" -> {
                json.beginArray()
                var rank = 0
                while (json.hasNext()) {
                    json.beginArray()
                    val left = json.nextString()
                    val right = json.nextString()
                    json.endArray()
                    merges[key(vocab.getValue(left), vocab.getValue(right))] =
                        Merge(rank++, vocab.getValue(left + right))
                }
                json.endArray()
            }
            else -> json.skipValue()
        }
        json.endObject()
    }

    fun encode(text: String): IntArray {
        val ids = mutableListOf(vocab.getValue("<s>"))
        var start = 0
        var index = 0
        while (index < text.length) {
            val match = addedByFirst[text[index]]?.firstOrNull { text.startsWith(it.text, index) }
            if (match == null) {
                index++
                continue
            }
            var end = index
            if (match.stripLeft) while (end > start && text[end - 1].isWhitespace()) end--
            encodeOrdinary(text.substring(start, end), ids)
            ids.add(match.id)
            index += match.text.length
            start = index
        }
        encodeOrdinary(text.substring(start), ids)
        ids.add(vocab.getValue("</s>"))
        require(ids.size <= 144) { "Use a phrase of 144 tokens or fewer, including BOS and EOS." }
        return ids.toIntArray()
    }

    private fun encodeOrdinary(text: String, output: MutableList<Int>) {
        for (match in split.findAll(text)) {
            val piece = buildString {
                for (byte in match.value.toByteArray(Charsets.UTF_8)) append(
                    alphabet[byte.toInt() and 255]
                )
            }
            // The pinned model sets ignore_merges=true.
            val whole = vocab[piece]
            if (whole != null) output.add(whole) else encodePiece(piece, output)
        }
    }

    private data class Candidate(val left: Int, val right: Int, val merge: Merge)

    private fun encodePiece(piece: String, output: MutableList<Int>) {
        val symbols = ArrayList<Int>(piece.length)
        for (character in piece) symbols.add(vocab.getValue(character.toString()))
        // Keep source positions while merging. For equal ranks, the leftmost pair wins.
        val prev = IntArray(symbols.size) { it - 1 }
        val next = IntArray(symbols.size) { it + 1 }
        val queue = PriorityQueue(compareBy<Candidate> { it.merge.rank }.thenBy { it.left })
        fun offer(left: Int) {
            if (left < 0) return
            val right = next[left]
            if (right >= symbols.size) return
            merges[key(symbols[left], symbols[right])]?.let {
                queue.add(Candidate(left, right, it))
            }
        }
        for (i in symbols.indices) offer(i)
        while (queue.isNotEmpty()) {
            val (left, right, rule) = queue.remove()
            if (next[left] != right || rule != merges[key(symbols[left], symbols[right])]) continue
            symbols[left] = rule.token
            next[left] = next[right]
            next[right] = symbols.size
            if (next[left] < symbols.size) prev[next[left]] = left
            offer(prev[left])
            offer(left)
        }
        var i = 0
        while (i < symbols.size) {
            output.add(symbols[i])
            i = next[i]
        }
    }
}
