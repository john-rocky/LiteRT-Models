package com.fluidspeech.demo

import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.util.Locale

interface Samples : Closeable {
    /** Fills a complete 479,840-sample window, except at end of input. */
    fun read(destination: FloatArray): Int
}

data class Word(val start: Int, val end: Int, val sample: Long) {
    val seconds get() = sample / 16000.0
}

class Transcript(tokenizer: File) {
    private val vocabulary = HashMap<Int, String>()
    private val special = HashSet<Int>()
    private val body = StringBuilder()
    private val index = ArrayList<Word>()
    val text get() = body.toString()
    val words: List<Word> get() = index
    private val lexical = Regex("""[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*""")

    init {
        val json = JSONObject(tokenizer.readText())
        val vocab = json.getJSONObject("model").getJSONObject("vocab")
        for (piece in vocab.keys()) vocabulary[vocab.getInt(piece)] = piece
        val added = json.getJSONArray("added_tokens")
        for (i in 0 until added.length()) {
            val token = added.getJSONObject(i)
            val id = token.getInt("id")
            vocabulary[id] = token.getString("content")
            if (token.getBoolean("special")) special.add(id)
        }
        val decoder = json.getJSONObject("decoder")
        require(decoder.getString("type") == "Metaspace" && decoder.getString("replacement") == "▁" &&
            decoder.getString("prepend_scheme") == "always")
    }

    fun append(ids: JSONArray, frames: JSONArray, startSample: Long) {
        val chunk = StringBuilder()
        val times = ArrayList<Long>()
        var first = true
        for (i in 0 until ids.length()) {
            val id = ids.getInt(i)
            if (id in special) continue
            val raw = vocabulary.getValue(id)
            val piece = raw.replace("▁", if (first) "" else " ")
            first = false
            val sample = startSample + frames.getInt(i) * 1280L
            chunk.append(piece)
            repeat(piece.length) { times.add(sample) }
        }
        if (chunk.isEmpty()) return
        if (body.isNotEmpty()) body.append(' ')
        val offset = body.length
        body.append(chunk)
        for (match in lexical.findAll(chunk)) {
            index.add(Word(offset + match.range.first, offset + match.range.last + 1, times[match.range.first]))
        }
    }

    fun hits(query: String): List<Word> = findHits(body, index, query)
}

internal fun findHits(body: CharSequence, index: List<Word>, query: String): List<Word> {
        val term = query.trim()
        return if (term.isEmpty()) emptyList() else index.filter {
            it.end - it.start == term.length && body.regionMatches(it.start, term, 0, term.length, ignoreCase = true)
        }
}

class Transcription(private val input: Samples, val transcript: Transcript,
                    private val progress: (Transcription) -> Unit) {
    companion object { init { System.loadLibrary("fluidspeech") } }
    val tokens = JSONArray()
    private val frames = JSONArray()
    private val durations = JSONArray()
    private val windows = JSONArray()
    private val stages = doubleArrayOf(0.0, 0.0, 0.0)
    private var windowStart = 0L
    var samples = 0L
        private set
    private var started = 0L
    var elapsedMs = 0.0
        private set
    var backend = ""
        private set

    fun run(modelDir: File, libraries: String, accelerator: String) {
        backend = accelerator
        started = System.nanoTime()
        nativeRun(modelDir.absolutePath, libraries, accelerator)
        updateElapsed()
    }

    private external fun nativeRun(models: String, libraries: String, backend: String)

    // Called synchronously by JNI on the worker thread. Never holds a recording in RAM.
    fun readWindow(buffer: FloatArray): Int {
        windowStart = samples
        val n = input.read(buffer)
        samples += n
        return n
    }

    fun onWindow(value: String) {
        val w = JSONObject(value)
        val ids = w.getJSONArray("tok")
        val fr = w.getJSONArray("frame")
        val dur = w.getJSONArray("dur")
        transcript.append(ids, fr, windowStart)
        for (i in 0 until ids.length()) {
            tokens.put(ids.getInt(i))
            frames.put(windows.length().toLong() * 375 + fr.getInt(i))
            durations.put(dur.getInt(i))
        }
        windows.put(JSONObject().put("start_sample", windowStart).put("samples", w.getInt("samples")).put("n_tok", ids.length()))
        listOf("mel_ms", "enc_ms", "dec_ms").forEachIndexed { i, key -> stages[i] += w.getDouble(key) }
        updateElapsed()
        progress(this)
    }

    private fun updateElapsed() { elapsedMs = (System.nanoTime() - started) / 1e6 }
    val audioSeconds get() = samples / 16000.0
    val speed get() = if (elapsedMs > 0) audioSeconds * 1000 / elapsedMs else 0.0

    fun status() = String.format(Locale.ROOT, "%.1f s audio  ·  %.1f s elapsed  ·  %.1f×  ·  %s",
        audioSeconds, elapsedMs / 1000.0, speed, backend.uppercase(Locale.ROOT))

    fun record(): JSONObject {
        val words = JSONArray()
        for (w in transcript.words) words.put(JSONArray().put(w.start).put(w.end).put(w.sample))
        return JSONObject().put("audio_seconds", audioSeconds).put("elapsed_ms", elapsedMs)
            .put("mel_ms", stages[0]).put("enc_ms", stages[1]).put("dec_ms", stages[2])
            .put("backend", backend).put("x_real_time", speed).put("token_count", tokens.length())
            .put("tok", tokens).put("frame", frames).put("dur", durations).put("windows", windows)
            .put("word_offsets_utf16_and_sample", words)
    }
}
