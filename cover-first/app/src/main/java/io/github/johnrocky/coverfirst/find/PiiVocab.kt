package io.github.johnrocky.coverfirst.find

import org.json.JSONObject
import java.io.InputStream
import java.util.PriorityQueue

class PiiTokenizer(json: InputStream) {
    private val split: Regex
    private val prefix: Int
    private val special: Map<Char, List<Added>>
    private val bytes: IntArray
    private val merges = MergeTable()

    private data class Added(val text: String, val id: Int)

    init {
        val file = VocabReader(json)
        val config = file.config()
        val added = config.getJSONArray("added_tokens")
        special = List(added.length()) { i ->
            val item = added.getJSONObject(i)
            Added(item.getString("content"), item.getInt("id"))
        }.sortedByDescending { it.text.length }.groupBy { it.text.first() }

        val pattern = config.getJSONObject("pre_tokenizer").getJSONArray("pretokenizers")
            .getJSONObject(0).getJSONObject("pattern").getString("Regex")
        // ByteLevel uses Unicode White_Space even on JVMs whose default is ASCII.
        split = Regex(pattern.replace("""\s""", """[\p{Z}\t-\r\u0085]""")
            .replace("""\S""", """[^\p{Z}\t-\r\u0085]"""))
        val template = config.getJSONObject("post_processor").getJSONArray("processors").getJSONObject(1)
        val first = template.getJSONArray("single").getJSONObject(0).getJSONObject("SpecialToken")
        prefix = template.getJSONObject("special_tokens").getJSONObject(first.getString("id"))
            .getJSONArray("ids").getInt(0)

        val vocab = file.vocabulary()
        // The byte alphabet keeps printable Latin-1 and remaps the gaps in order.
        var extra = 256
        bytes = IntArray(256) { b ->
            val code = if (b in 33..126 || b in 161..172 || b in 174..255) b else extra++
            vocab.id(vocab.step(0, code))
        }
        file.readMerges(vocab, merges)
    }

    fun encode(text: String): Encoding {
        val output = Output(text.length + 1)
        output.add(prefix, 0, 0)
        var from = 0
        var i = 0
        while (i < text.length) {
            val item = special[text[i]]?.firstOrNull { text.startsWith(it.text, i) }
            if (item == null) {
                i++
                continue
            }
            ordinary(text, from, i, output)
            output.add(item.id, i, i + item.text.length)
            i += item.text.length
            from = i
        }
        ordinary(text, from, text.length, output)
        return output.encoding()
    }

    private fun ordinary(text: String, from: Int, end: Int, output: Output) {
        if (from == end) return
        val matcher = split.toPattern().matcher(text).region(from, end)
        while (matcher.find()) {
            val piece = matcher.group()
            val raw = piece.toByteArray()
            if (raw.size == 1) {
                output.add(bytes[raw[0].toInt()], matcher.start(), matcher.end())
            } else {
                merge(piece, raw, matcher.start(), output)
            }
        }
    }

    private data class PairAt(val rule: Int, val index: Int)

    private fun merge(piece: String, raw: ByteArray, base: Int, output: Output) {
        val size = raw.size
        val ids = IntArray(size) { bytes[raw[it].toInt() and 255] }
        val next = IntArray(size) { it + 1 }
        val prev = IntArray(size) { it - 1 }
        val queue = PriorityQueue(compareBy<PairAt> { it.rule ushr 16 }.thenBy { it.index })

        fun offer(i: Int) {
            if (i < 0 || next[i] == size) return
            val rule = merges[ids[i], ids[next[i]]]
            if (rule != -1) queue.add(PairAt(rule, i))
        }

        for (i in 0 until size - 1) offer(i)
        while (queue.isNotEmpty()) {
            val (rule, i) = queue.remove()
            val j = next[i]
            // A higher-priority merge may have consumed one side of this pair.
            if (j == size || merges[ids[i], ids[j]] != rule) continue
            ids[i] = rule and 0xffff
            next[i] = next[j]
            next[j] = size
            if (next[i] < size) prev[next[i]] = i
            offer(prev[i])
            offer(i)
        }

        // Each byte of a split code point owns the entire source character.
        var offset = 0
        var i = 0
        while (i < size) {
            val start = offset
            val end = next[i]
            for (k in i until end) {
                if (k + 1 == size || raw[k + 1].toInt() and 0xc0 != 0x80) {
                    offset += Character.charCount(piece.codePointAt(offset))
                }
            }
            val finish = if (end < size && raw[end].toInt() and 0xc0 == 0x80) {
                offset + Character.charCount(piece.codePointAt(offset))
            } else offset
            output.add(ids[i], base + start, base + finish)
            i = end
        }
    }

    private class Output(capacity: Int) {
        private var ids = IntArray(capacity)
        private var starts = IntArray(capacity)
        private var ends = IntArray(capacity)
        private var size = 0

        fun add(id: Int, start: Int, end: Int) {
            if (size == ids.size) {
                ids = ids.copyOf(size * 2)
                starts = starts.copyOf(size * 2)
                ends = ends.copyOf(size * 2)
            }
            ids[size] = id
            starts[size] = start
            ends[size++] = end
        }

        fun encoding() = Encoding(ids.copyOf(size), starts.copyOf(size), ends.copyOf(size))
    }
}

// IDs and ranks each fit in 16 bits. Keep the hot lookup free of boxed keys.
private class MergeTable {
    private val keys = IntArray(1 shl 17)
    private val rules = IntArray(keys.size) { -1 }

    private fun slot(key: Int): Int {
        var index = (key * -1640531527) ushr 15
        while (rules[index] != -1 && keys[index] != key) index = (index + 1) and (keys.size - 1)
        return index
    }

    fun add(left: Int, right: Int, rank: Int, result: Int) {
        require(rank < 65535 && result < 65536)
        val key = (left shl 16) or right
        val index = slot(key)
        keys[index] = key
        rules[index] = (rank shl 16) or result
    }

    operator fun get(left: Int, right: Int) = rules[slot((left shl 16) or right)]
}

// Only the configuration needs a JSON tree. Read the large, fixed-layout
// vocabulary and pair arrays directly so their objects can be discarded at once.
private class VocabReader(json: InputStream) {
    private val reader = json.reader()
    private val buffer = CharArray(16384)
    private var pos = 0
    private var limit = 0

    private fun fill() {
        limit = reader.read(buffer)
        require(limit > 0) { "Unexpected end of vocabulary" }
        pos = 0
    }

    private fun current(): Char {
        if (pos == limit) fill()
        return buffer[pos]
    }

    private fun take(): Char = current().also { pos++ }

    // These fields precede the large tables. Retain just the small header
    // and reuse the character buffer for the rest of the input.
    private fun before(marker: String): String {
        val header = StringBuilder()
        while (true) {
            if (pos == limit) fill()
            val from = maxOf(0, header.length - marker.length + 1)
            header.append(buffer, pos, limit - pos)
            val index = header.indexOf(marker, from)
            if (index >= 0) {
                pos = limit - (header.length - index - marker.length)
                return header.substring(0, index)
            }
            pos = limit
        }
    }

    fun config() = JSONObject(before("\"model\"") + "\"model\":null}")

    fun vocabulary(): Vocabulary {
        before("\"vocab\"")
        expect(':')
        expect('{')
        val vocab = Vocabulary()
        while (peek() != '}') {
            val node = readWord(vocab)
            expect(':')
            peek()
            var id = 0
            while (current() in '0'..'9') id = id * 10 + (take() - '0')
            vocab.setId(node, id)
            if (peek() == ',') pos++
        }
        return vocab
    }

    fun readMerges(vocab: Vocabulary, table: MergeTable) {
        before("\"merges\"")
        expect(':')
        expect('[')
        var rank = 0
        while (peek() == '[') {
            pos++
            val left = readWord(vocab)
            expect(',')
            val right = readWord(vocab, left)
            expect(']')
            table.add(vocab.id(left), vocab.id(right), rank++, vocab.id(combined))
            if (peek() == ',') pos++
        }
        expect(']')
    }

    private fun peek(): Char {
        while (current() <= ' ') pos++
        return current()
    }

    private fun expect(c: Char) {
        require(peek() == c) { "Expected $c" }
        pos++
    }

    // Walk the right word and the concatenation together. No strings or
    // intermediate pairs need to be allocated in the merge loop.
    private var combined = 0

    private fun readWord(vocab: Vocabulary, prefix: Int = 0): Int {
        expect('"')
        var node = 0
        combined = prefix
        while (true) {
            var c = take()
            if (c == '"') return node
            if (c == '\\') {
                c = take()
                if (c == 'u') {
                    var code = 0
                    repeat(4) { code = code * 16 + take().digitToInt(16) }
                    c = code.toChar()
                }
            }
            node = vocab.step(node, c.code)
            if (prefix != 0) combined = vocab.step(combined, c.code)
        }
    }
}

// A temporary trie for the 64K vocabulary. Node zero is the root. Each other
// node is the slot of its incoming edge, keyed by parent and alphabet symbol.
private class Vocabulary {
    private val edges = IntArray(1 shl 18)
    private val ids = IntArray(edges.size) { -1 }

    fun step(parent: Int, symbol: Int): Int {
        val key = (parent shl 9) or symbol
        var node = (key * -1640531527) ushr 14
        while (node == 0 || (edges[node] != 0 && edges[node] != key)) {
            node = (node + 1) and (edges.size - 1)
        }
        edges[node] = key
        return node
    }

    fun setId(node: Int, id: Int) {
        ids[node] = id
    }

    fun id(node: Int): Int = ids[node].also { require(it >= 0) }
}
