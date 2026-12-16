package io.github.johnrocky.litert.ovisreceipt

import android.os.SystemClock
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors

/** All initialization and requests share one worker and one engine for this app process. */
internal object ReaderEngine {
  val worker = Executors.newSingleThreadExecutor()
  private var engine: Engine? = null

  fun prepare(files: File, cache: File, status: (String) -> Unit) {
    if (engine != null) return
    val model = ModelStore.obtain(files, status)
    status("Preparing the model...")
    val candidate =
      Engine(
        EngineConfig(
          modelPath = model.path,
          cacheDir = cache.path,
          backend = Backend.CPU(threadCount = 4),
          visionBackend = Backend.CPU(threadCount = 4),
          maxNumTokens = Receipt.CONTEXT,
          maxNumImages = 1,
        )
      )
    try {
      candidate.initialize()
      engine = candidate
    } catch (e: Exception) {
      runCatching { candidate.close() }
      throw e
    }
  }

  data class Result(val raw: String, val firstMs: Long?, val totalMs: Long)

  @OptIn(ExperimentalApi::class)
  fun read(request: ReadRequest, tapped: Long, stream: (String) -> Unit): Result {
    val sampler = SamplerConfig(topK = Receipt.TOP_K, topP = 0.95, temperature = 1.0, seed = 0)
    return checkNotNull(engine)
      .createConversation(ConversationConfig(samplerConfig = sampler))
      .use { conversation ->
        val parts =
          request.parts.map {
            when (it) {
              is Part.Image -> Content.ImageFile(it.path)
              is Part.Text -> Content.Text(it.text)
            }
          }
        val text = StringBuilder()
        val done = CountDownLatch(1)
        var first: Long? = null
        var last: Long? = null
        var failure: Throwable? = null
        conversation.sendMessageAsync(
          Contents.of(*parts.toTypedArray()),
          object : MessageCallback {
            override fun onMessage(message: Message) {
              val elapsed = SystemClock.elapsedRealtime() - tapped
              for (part in message.contents.contents) {
                if (part is Content.Text && part.text.isNotEmpty()) {
                  if (first == null) first = elapsed
                  last = elapsed
                  text.append(part.text)
                  stream(part.text)
                }
              }
            }

            override fun onDone() {
              done.countDown()
            }

            override fun onError(throwable: Throwable) {
              failure = throwable
              done.countDown()
            }
          },
          maxOutputToken = Receipt.OUTPUT_TOKENS,
        )
        done.await()
        failure?.let { throw IllegalStateException("Read failed: ${it.message}", it) }
        Result(text.toString(), first, last ?: (SystemClock.elapsedRealtime() - tapped))
      }
  }
}
