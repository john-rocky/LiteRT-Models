package io.github.johnrocky.tinytools

import android.os.SystemClock
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.time.LocalDate
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.logging.Logger

/**
 * Makes tools out of sentences: Qwen3.5-4B on the phone's GPU with LiteRT-LM. Every question is a conversation of its own, never a copy of
 * one (with LiteRT-LM 0.21.0 on a computer, copies of a conversation with this model answered differently after other copies). The model answers freely, and each answer is
 * read against its form while it is written; one that leaves the form is asked for again, held to it by LiteRT-LM ([Way.FREE_FIRST]).
 * Use it from one thread; only [stop] may be called from another.
 */
class Maker(model: File, cache: File, private val forms: Forms, private val way: Way = Way.FREE_FIRST) : ToolMaker, AutoCloseable {
    /** HELD and FREE are for tests: LiteRT-LM holds every answer to its form, or none. */
    enum class Way { HELD, FREE, FREE_FIRST }

    /** Times start at make or change. Retries include the pick, even if it was made ahead. */
    class Made(val kind: Kind, val json: String, val kindMs: Long, val firstMs: Long, val doneMs: Long, val heldAgain: Int = 0, val ahead: Boolean = false)

    /** The person went back while the tool was being made. */
    class Stopped : IllegalStateException("Stopped.")

    class NotATool(val heldAgain: Int = 0) : IllegalStateException("I can’t make that one. I make timers, counters, running totals, random picks, calculators, days until a date, checklists and dice.")

    /** The phone's GPU gave no sign of life any more. This maker is of no use after that. */
    class Stuck : IllegalStateException("The model does not answer any more. Please close the app and open it again.")

    private val engine = Engine(
        EngineConfig(
            modelPath = model.absolutePath,
            backend = if (BuildConfig.CPU) Backend.CPU() else Backend.GPU(),
            maxNumTokens = 2048,
            cacheDir = if (BuildConfig.CPU) ":nocache" else cache.apply { mkdirs() }.absolutePath,
        ),
    )
    private val think = ThinkingConfig(enableThinking = false)
    private val extra = mapOf("enable_thinking" to false)

    private class Ready(val kind: Kind?, val change: Boolean, val day: LocalDate, val form: Form, val conversation: Conversation)
    private class Answer(val text: String, val retries: Int)
    private class Pick(val wish: String, val day: LocalDate, val kind: Kind?, val retries: Int)
    private var ready: Ready? = null
    private var picked: Pick? = null

    private class Turn {
        val enough = CountDownLatch(1)
        @Volatile var cancelled = false
    }

    private var unusable = false
    @Volatile private var writing: Turn? = null

    init {
        try {
            engine.initialize()
        } catch (failure: Throwable) {
            runCatching { engine.close() }
            throw failure
        }
    }

    override fun prepare(kind: Kind?) = prepare(kind, LocalDate.now())

    override fun ahead(wish: String, stopped: () -> Boolean, onKind: (Kind) -> Unit) = ahead(wish, LocalDate.now(), stopped, onKind)

    override fun make(wish: String, stopped: () -> Boolean, onKind: (Kind) -> Unit, onText: (String) -> Unit): Made =
        make(wish, LocalDate.now(), stopped, onKind, onText)

    override fun change(kind: Kind, json: String, words: String, stopped: () -> Boolean, onText: (String) -> Unit): Made =
        change(kind, json, words, LocalDate.now(), stopped, onText)

    /** Lets the model read its instructions before the words are there: which kind, or a change of a tool of this [kind], or that kind filled in anew. */
    fun prepare(kind: Kind? = null, today: LocalDate = LocalDate.now(), change: Boolean = kind != null) {
        if (unusable) throw Stuck()
        picked = null
        ready?.let { if (it.kind == kind && it.change == change && it.day == today) return }
        drop()
        ready = open(kind, change, today, way == Way.HELD)
    }

    private fun limit(kind: Kind?, held: Boolean) = if (kind == null && !held) 20 else MOST

    private fun open(kind: Kind?, change: Boolean, today: LocalDate, held: Boolean): Ready {
        val form = if (kind == null) forms.pick else forms.of(kind, today).let { if (change) it else it.forNew() }
        val conversation = engine.createConversation(
            ConversationConfig(
                systemInstruction = Contents.of(form.system),
                initialMessages = form.examples.flatMap { (asked, answered) -> listOf(Message.user(asked), Message.model(answered)) },
                samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0, seed = 0),
                maxOutputToken = limit(kind, held),
                thinkingConfig = think,
                extraContext = extra,
                prefillPrefaceOnInit = true,
                enableResponseFormat = held,
            ),
        )
        return Ready(kind, change, today, form, conversation)
    }

    private fun pick(wish: String, today: LocalDate, stopped: () -> Boolean): Pick {
        val answer = ask(null, false, wish, today, stopped) {}
        val word = answer.text.trim()
        val kind = if (word == "none") null else checkNotNull(Kind.of(word)) { "no such kind" }
        return Pick(wish, today, kind, answer.retries)
    }

    fun ahead(wish: String, today: LocalDate, stopped: () -> Boolean = { false }, onKind: (Kind) -> Unit = {}) {
        val start = SystemClock.elapsedRealtime()
        val result = pick(wish, today, stopped)
        if (stopped()) throw Stopped()
        if (result.kind != null) {
            onKind(result.kind)
            prepare(result.kind, today, change = false)
        }
        if (stopped()) {
            drop()
            throw Stopped()
        }
        picked = result
        Logger.getLogger("TinyTools").info("ahead ${result.kind?.word ?: "none"} in ${SystemClock.elapsedRealtime() - start} ms")
    }

    /** Makes a new tool. [onKind] gets its kind, then [onText] the JSON so far, each time it grows. */
    fun make(wish: String, today: LocalDate, stopped: () -> Boolean = { false }, onKind: (Kind) -> Unit = {}, onText: (String) -> Unit = {}): Made {
        val start = SystemClock.elapsedRealtime()
        if (stopped()) throw Stopped()
        val hit = picked?.takeIf { it.wish == wish && it.day == today }
        picked = null
        val result = hit ?: pick(wish, today, stopped)
        val kind = result.kind ?: throw NotATool(result.retries)
        val kindMs = SystemClock.elapsedRealtime() - start
        onKind(kind)
        return fill(kind, false, wish, today, start, kindMs, stopped, onText, result.retries, hit != null)
    }

    /** Changes a tool: [json] is what the model wrote before. */
    fun change(kind: Kind, json: String, words: String, today: LocalDate, stopped: () -> Boolean = { false }, onText: (String) -> Unit = {}): Made {
        return fill(kind, true, Forms.change(json, words), today, SystemClock.elapsedRealtime(), 0, stopped, onText)
    }

    private fun fill(kind: Kind, change: Boolean, words: String, today: LocalDate, start: Long, kindMs: Long, stopped: () -> Boolean, onText: (String) -> Unit, retries: Int = 0, ahead: Boolean = false): Made {
        var firstMs = 0L
        val answer = ask(kind, change, words, today, stopped) {
            if (firstMs == 0L) firstMs = SystemClock.elapsedRealtime() - start
            onText(it)
        }
        return Made(kind, answer.text, kindMs, firstMs, SystemClock.elapsedRealtime() - start, retries + answer.retries, ahead)
    }

    /** Ends the answer that is being written: nobody waits for it any more. */
    override fun stop() {
        writing?.let {
            it.cancelled = true
            it.enough.countDown()
        }
    }

    private fun ask(kind: Kind?, change: Boolean, words: String, today: LocalDate, stopped: () -> Boolean, onText: (String) -> Unit): Answer {
        if (stopped()) throw Stopped()
        prepare(kind, today, change)
        val first = checkNotNull(ready)
        ready = null
        val text = write(first, words, way, stopped, onText)
        if (text != null) return Answer(text, 0)
        if (stopped()) throw Stopped()
        val retry = open(kind, change, today, true)
        return Answer(checkNotNull(write(retry, words, Way.HELD, stopped, onText)), 1)
    }

    /** Null asks for a held retry. Only the worker cancels and closes a conversation. */
    private fun write(chat: Ready, words: String, mode: Way, stopped: () -> Boolean, onText: (String) -> Unit): String? {
        val conversation = chat.conversation
        try {
            val turn = Turn().also { writing = it }
            val enough = turn.enough
            val ended = CountDownLatch(1)
            val answer = StringBuilder()
            val checker = if (mode == Way.FREE_FIRST) chat.form.checker else null
            val format = if (mode != Way.HELD) null else if (chat.kind == null) ResponseFormat.regex(chat.form.shape) else ResponseFormat.json(chat.form.shape)
            var length = 0
            var failure: Throwable? = null
            fun end() { ended.countDown(); enough.countDown() }
            if (stopped() || turn.cancelled) throw Stopped()
            conversation.sendMessageStream(
                Message.user(words),
                object : MessageCallback {
                    override fun onMessage(message: Message) {
                        if (enough.count == 0L) return
                        try {
                            val before = answer.length
                            for (content in message.contents.contents) if (content is Content.Text) answer.append(content.text)
                            if (before == answer.length) return
                            val text = answer.toString()
                            length = checker?.read(text) ?: 0
                            if (length >= 0) onText(if (length > 0) text.take(length) else text)
                            if (length != 0) enough.countDown()
                        } catch (error: Throwable) {
                            failure = error
                            enough.countDown()
                        }
                    }

                    override fun onDone() = end()

                    override fun onError(throwable: Throwable) {
                        if (enough.count > 0L) failure = throwable
                        end()
                    }
                },
                extraContext = extra,
                maxOutputToken = limit(chat.kind, mode == Way.HELD),
                thinkingConfig = think,
                responseFormat = format,
            )
            val inTime = enough.await(if (BuildConfig.CPU) 15 else 2, TimeUnit.MINUTES)
            // A complete answer nearly always ends by itself with the next step; only one that goes on is broken off.
            if (length > 0) ended.await(200, TimeUnit.MILLISECONDS)
            if (ended.count > 0L) conversation.cancelProcess()
            unusable = !ended.await(1, TimeUnit.MINUTES)
            if (unusable) throw Stuck()
            if (turn.cancelled || stopped()) throw Stopped()
            check(inTime) { "It took too long." }
            failure?.let { throw IllegalStateException(it.message ?: "The model gave no reason.", it) }
            if (checker == null) return answer.toString()
            return if (length > 0) answer.substring(0, length) else null
        } finally {
            writing = null
            if (!unusable) conversation.close() // it would wait for the end that does not come
        }
    }

    private fun drop() {
        picked = null
        ready?.conversation?.close()
        ready = null
    }

    override fun close() {
        if (unusable) return
        drop()
        engine.close()
    }

    private companion object {
        const val MOST = 500
    }
}
