package io.github.johnrocky.tinytools

import org.json.JSONArray
import org.json.JSONTokener
import java.util.regex.Pattern

/** A prefix of a picker word or of the ordered JSON in a form. */
class Shape(shape: String) {
    private val schema = if (shape.trimStart().startsWith('{')) Rule(JSONTokener(shape)) else null
    private val words = if (schema != null) emptyList() else shape.removeSurrounding("(", ")").split('|').also {
        require(it.all { word -> word.matches(Regex("[a-z]+")) })
    }

    /** -1 for impossible, 0 for unfinished, otherwise the end of the answer. */
    fun read(text: String): Int {
        val input = Input(text)
        input.space()
        if (schema == null) {
            val start = input.at
            while (input.at < text.length && text[input.at].isLetterOrDigit()) input.at++
            val word = text.substring(start, input.at)
            if (word in words) return input.at
            return if (input.at == text.length && words.any { it.startsWith(word) }) 0 else -1
        }
        return try {
            input.value(schema)
            input.at
        } catch (_: More) {
            0
        } catch (_: Wrong) {
            -1
        }
    }

    // JSONObject does not keep property order on the JVM.
    private class Rule(source: JSONTokener) {
        private val fields = linkedMapOf<String, Rule>()
        private val required = mutableSetOf<String>()
        val names: List<String>
        fun required(name: String) = name in required
        fun field(name: String) = fields.getValue(name)
        var type = ""
        lateinit var item: Rule
        var low = 0
        var high = Int.MAX_VALUE
        var minimum: Double? = null
        var pattern: Pattern? = null

        init {
            val keys = mutableSetOf<String>()
            members(source) { key ->
                require(keys.add(key))
                when (key) {
                    "type" -> type = source.nextValue() as String
                    "properties" -> members(source) { name -> fields[name] = Rule(source) }
                    "required" -> {
                        val list = source.nextValue() as JSONArray
                        for (i in 0 until list.length()) required.add(list.getString(i))
                    }
                    "additionalProperties" -> require(source.nextValue() == false)
                    "items" -> item = Rule(source)
                    "minItems" -> low = source.nextValue() as Int
                    "maxItems" -> high = source.nextValue() as Int
                    "minimum" -> minimum = (source.nextValue() as Number).toDouble()
                    "pattern" -> pattern = Pattern.compile(source.nextValue() as String)
                    else -> error("Unknown keyword $key")
                }
            }
            names = fields.keys.toList()
            val allowed = when (type) {
                "object" -> {
                    require(fields.keys.containsAll(required))
                    setOf("properties", "required", "additionalProperties")
                }
                "array" -> {
                    require(::item.isInitialized && low in 0..high)
                    setOf("items", "minItems", "maxItems")
                }
                "string" -> setOf("pattern")
                "integer", "number" -> setOf("minimum")
                else -> error("Unknown type $type")
            }
            require(allowed.containsAll(keys - "type"))
        }

        private fun members(source: JSONTokener, read: (String) -> Unit) {
            require(source.nextClean() == '{')
            if (source.nextClean() == '}') return
            source.back()
            while (true) {
                val name = source.nextValue() as String
                require(source.nextClean() == ':')
                read(name)
                when (source.nextClean()) {
                    '}' -> return
                    ',' -> continue
                    else -> error("Expected comma or end of object")
                }
            }
        }
    }

    private object More : RuntimeException()
    private object Wrong : RuntimeException()

    private class Input(val text: String) {
        var at = 0
        private fun peek() = text.getOrNull(at) ?: throw More
        private fun next() = peek().also { at++ }
        fun space() { while (at < text.length && text[at] in " \t\r\n") at++ }
        private fun expect(c: Char) { if (next() != c) throw Wrong }

        fun value(rule: Rule) {
            space()
            when (rule.type) {
                "object" -> {
                    expect('{')
                    space()
                    val names = rule.names
                    var index = 0
                    while (true) {
                        var end = index
                        while (end < names.size && !rule.required(names[end])) end++
                        if (end == names.size && peek() == '}') { at++; return }
                        if (index == names.size) throw Wrong
                        if (index > 0) { expect(','); space() }
                        val key = string(names.subList(index, minOf(end + 1, names.size)))
                        index = names.indexOf(key) + 1
                        space()
                        expect(':')
                        value(rule.field(key))
                        space()
                    }
                }
                "array" -> {
                    expect('[')
                    space()
                    var count = 0
                    while (true) {
                        if (count >= rule.low && peek() == ']') { at++; return }
                        if (count == rule.high) throw Wrong
                        if (count > 0) expect(',')
                        value(rule.item)
                        count++
                        space()
                    }
                }
                "string" -> string(pattern = rule.pattern)
                else -> number(rule)
            }
        }

        private fun string(keys: List<String>? = null, pattern: Pattern? = null): String {
            expect('"')
            val out = if (keys != null || pattern != null) StringBuilder() else null
            while (true) {
                val c = next()
                if (c == '"') {
                    val s = out?.toString() ?: return ""
                    if (keys != null && s !in keys || pattern != null && !pattern.matcher(s).matches()) throw Wrong
                    return s
                }
                if (c < ' ') throw Wrong
                val decoded = if (c == '\\') escape() else c
                if (out == null) continue
                out.append(decoded)
                if (keys != null && keys.none { it.startsWith(out) }) throw Wrong
                if (pattern != null) {
                    val match = pattern.matcher(out)
                    if (!match.matches() && !match.hitEnd()) throw Wrong
                }
            }
        }

        private fun escape(): Char = when (val c = next()) {
            '"', '\\', '/' -> c
            'b' -> '\b'
            'f' -> '\u000c'
            'n' -> '\n'
            'r' -> '\r'
            't' -> '\t'
            'u' -> {
                var code = 0
                repeat(4) {
                    val digit = next()
                    if (digit !in "0123456789abcdefABCDEF") throw Wrong
                    code = 16 * code + digit.digitToInt(16)
                }
                code.toChar()
            }
            else -> throw Wrong
        }

        private fun digits() {
            if (next() !in '0'..'9') throw Wrong
            while (at < text.length && text[at] in '0'..'9') at++
        }

        private fun number(rule: Rule) {
            val start = at
            val minimum = rule.minimum
            if (peek() == '-') {
                if (minimum != null && minimum >= 0) throw Wrong
                at++
            }
            if (peek() == '0') at++ else digits()
            if (rule.type == "number") {
                if (text.getOrNull(at) == '.') { at++; digits() }
                if (text.getOrNull(at)?.lowercaseChar() == 'e') {
                    at++
                    if (peek() == '+' || peek() == '-') at++
                    digits()
                }
            }
            if (minimum != null && minimum != 0.0 && text.substring(start, at).toDouble() < minimum) {
                if (at == text.length) throw More
                throw Wrong
            }
        }
    }
}
