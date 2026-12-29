package io.github.johnrocky.flyertocalendar

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Ternary-Bonsai-2-2B on the phone's GPU with LiteRT-LM. One conversation for each photo. */
class Reader(model: File, cache: File) : AutoCloseable {
    private val backend = if (BuildConfig.CPU) Backend.CPU() else Backend.GPU()
    private val engine = Engine(
        EngineConfig(
            modelPath = model.absolutePath,
            backend = backend,
            visionBackend = backend,
            maxNumTokens = 2048,
            maxNumImages = 1,
            cacheDir = if (BuildConfig.CPU) ":nocache" else cache.apply { mkdirs() }.absolutePath,
        ),
    )

    private val think = ThinkingConfig(enableThinking = false)
    private val extra = mapOf("enable_thinking" to false)

    @Volatile private var enough = CountDownLatch(0)

    init {
        try {
            engine.initialize()
        } catch (failure: Throwable) {
            runCatching { engine.close() }
            throw failure
        }
    }

    private fun converse(most: Int = MOST) = engine.createConversation(
        ConversationConfig(
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0, seed = 0),
            maxOutputToken = most,
            thinkingConfig = think,
            extraContext = extra,
        ),
    )

    /** The first conversation after a start takes the phone several seconds to open, the later ones next to nothing. */
    fun warmUp() = converse().close()

    /** Ends the answer that is being written: nobody waits for it any more. */
    fun stop() = enough.countDown()

    /** The phone's GPU gave no sign of life any more. This reader is of no use after that. */
    class Stuck : IllegalStateException("It does not answer any more. Please close the app and open it again.")

    /** Asks for the event on the photo, or for every line of it. [onText] gets the whole answer so far, each time it grows. */
    fun read(png: ByteArray, ask: String = ASK, onText: (String) -> Unit): String {
        val most = if (ask == ALL) MOST_OF_ALL else MOST
        val conversation = converse(most)
        var stuck = false
        try {
            val enough = CountDownLatch(1).also { this.enough = it }
            val ended = CountDownLatch(1)
            val answer = StringBuilder()
            var pieces = 0
            var failure: Throwable? = null
            fun end() { ended.countDown(); enough.countDown() }
            conversation.sendMessageAsync(
                Message.user(Contents.of(Content.ImageBytes(png), Content.Text(ask))),
                object : MessageCallback {
                    override fun onMessage(message: Message) {
                        if (enough.count == 0L) return
                        pieces++
                        for (content in message.contents.contents) if (content is Content.Text) answer.append(content.text)
                        onText(clean(answer.toString()))
                        if (if (ask == ALL) goesRound(answer.toString()) else goesInCircles(answer.toString())) enough.countDown()
                    }

                    override fun onDone() = end()

                    override fun onError(throwable: Throwable) {
                        if (enough.count > 0L) failure = throwable
                        end()
                    }
                },
                extraContext = extra,
                maxOutputToken = most,
                thinkingConfig = think,
            )
            val inTime = enough.await(3, TimeUnit.MINUTES)
            if (ended.count > 0L) conversation.cancelProcess()
            stuck = !ended.await(1, TimeUnit.MINUTES)
            if (stuck) throw Stuck()
            check(inTime) { "It took too long." }
            failure?.let { throw IllegalStateException(it.message ?: "It gave no reason.", it) }
            Log.i("FlyerToCalendar", "The answer came in $pieces pieces.")
            // At its limit the model stops in the middle of a line, and "June 1" may have been "June 19". A piece can be more than one token.
            return clean(answer.toString().let { if (pieces < most - 8) it else it.substringBeforeLast('\n') })
        } finally {
            if (!stuck) conversation.close() // it would wait for the end that does not come
        }
    }

    override fun close() = engine.close()

    companion object {
        const val ASK = "Read this poster and give the title of the event, its date, its time and its place, one per line."
        const val ALL = "Read all the text on this poster, line by line."
        private const val MOST = 160
        private const val MOST_OF_ALL = 512

        /** The model wrote the same line three times, or began its answer again: nothing new will come. */
        internal fun goesInCircles(answer: String): Boolean {
            val whole = answer.substringBeforeLast('\n', "").lines().map { it.trim() }.filter { it.isNotEmpty() }
            return whole.isNotEmpty() && whole.count { it == whole.last() } > 2 || answer.substringBefore("</think>", "").isNotBlank()
        }

        /** The same for every line of a photo, where one line may stand in many places: the last lines came three times in a row. */
        internal fun goesRound(answer: String): Boolean {
            val lines = answer.substringBeforeLast('\n', "").lines().map { it.trim() }.filter { it.isNotEmpty() }
            return (1..4).any { n -> lines.size >= 3 * n && lines.takeLast(3 * n).chunked(n).distinct().size == 1 }
        }

        /** The model sometimes closes a thought it never opened and says the same again: only what came first counts. */
        internal fun clean(answer: String) = answer.substringBefore("</think>").ifBlank { answer.substringAfter("</think>") }.trim()
    }
}
