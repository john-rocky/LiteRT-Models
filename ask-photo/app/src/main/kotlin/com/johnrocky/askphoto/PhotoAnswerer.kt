package com.johnrocky.askphoto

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
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

internal data class Answer(val text: String, val firstMs: Long?, val totalMs: Long)

internal class PhotoAnswerer(private val cacheDir: File) {
    private val access = Mutex()
    private var engine: Engine? = null

    suspend fun load(file: File) = access.withLock {
        if (engine != null) return@withLock
        val candidate = Engine(
            EngineConfig(
                modelPath = file.absolutePath,
                backend = Backend.CPU(),
                visionBackend = Backend.CPU(),
                maxNumTokens = 2_048,
                maxNumImages = 1,
                cacheDir = cacheDir.absolutePath,
            ),
        )
        try {
            candidate.initialize()
        } catch (error: Exception) {
            if (candidate.isInitialized()) candidate.close()
            throw error
        }
        engine = candidate
    }

    suspend fun ask(
        photo: Photo,
        question: String,
        startedAt: Long,
        onText: (String) -> Unit,
    ): Answer = access.withLock {
        val current = checkNotNull(engine)
        val config = ConversationConfig(
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
            maxOutputToken = 256,
        )
        val prompt = Contents.of(Content.ImageBytes(photo.jpeg), Content.Text(question))
        current.createConversation(config).use { conversation ->
            val answer = StringBuilder()
            var firstMs: Long? = null
            var totalMs = 0L
            try {
                chunks(conversation, prompt).collect { chunk ->
                    val elapsed = chunk.at - startedAt
                    if (chunk.text == null) {
                        totalMs = elapsed
                    } else {
                        if (firstMs == null && chunk.text.isNotBlank()) firstMs = elapsed
                        answer.append(chunk.text)
                        onText(answer.toString())
                    }
                }
            } catch (cancelled: CancellationException) {
                conversation.cancelProcess()
                throw cancelled
            }
            Answer(answer.toString(), firstMs, totalMs)
        }
    }

    suspend fun close() = access.withLock {
        val previous = engine
        engine = null
        previous?.close()
    }

    private data class Chunk(val text: String?, val at: Long = SystemClock.elapsedRealtime())

    private fun chunks(conversation: Conversation, prompt: Contents) = callbackFlow {
        conversation.sendMessageAsync(prompt, object : MessageCallback {
            override fun onMessage(message: Message) {
                val text = message.toString()
                if (text.isNotEmpty()) trySend(Chunk(text))
            }

            override fun onDone() {
                trySend(Chunk(null))
                close()
            }

            override fun onError(throwable: Throwable) {
                close(throwable)
            }
        })
        awaitClose {}
    }.buffer(Channel.UNLIMITED)
}
