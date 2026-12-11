package io.github.johnrocky.litert.formulareader

import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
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

  private var firstConversation: Conversation? = null
  private var forcedCpu: Boolean? = null
  var backend = ""
    private set

  private val conversationConfig =
    ConversationConfig(
      samplerConfig = SamplerConfig(topK = 1, topP = 0.95, temperature = 1.0, seed = 0)
    )

  fun prepare(files: File, cache: File, cpuOnly: Boolean, status: (String) -> Unit) {
    if (engine != null && forcedCpu == cpuOnly) return
    firstConversation?.close()
    firstConversation = null
    engine?.close()
    engine = null
    val model = ModelStore.obtain(files, status)
    val cpu = Backend.CPU(threadCount = 4)
    val choices = if (cpuOnly) listOf(cpu) else listOf(Backend.GPU(), cpu)
    for (choice in choices) {
      val name = if (choice is Backend.GPU) "GPU" else "CPU"
      status("Preparing model · $name")
      var candidate: Engine? = null
      try {
        candidate =
          Engine(
            EngineConfig(
              modelPath = model.path,
              cacheDir = cache.path,
              backend = choice,
              visionBackend = cpu,
              maxNumTokens = 4096,
              maxNumImages = 1,
            )
          )
        candidate.initialize()
        firstConversation = candidate.createConversation(conversationConfig)
        engine = candidate
        forcedCpu = cpuOnly
        backend = name
        return
      } catch (failure: Exception) {
        runCatching { candidate?.close() }
        if (choice !is Backend.GPU) throw failure
        Log.w("FormulaEngine", "GPU initialization failed; trying CPU", failure)
      }
    }
  }

  data class Result(val raw: String, val firstMs: Long?, val totalMs: Long)

  @OptIn(ExperimentalApi::class)
  fun read(png: File, tapped: Long, stream: (String) -> Unit): Result {
    val session = firstConversation ?: checkNotNull(engine).createConversation(conversationConfig)
    firstConversation = null
    return session.use { conversation ->
      val contents = Contents.of(Content.ImageFile(png.absolutePath), Content.Text(Formula.prompt))
      val text = StringBuilder()
      val done = CountDownLatch(1)
      var first: Long? = null
      var last: Long? = null
      var failure: Throwable? = null
      conversation.sendMessageAsync(
        contents,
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
        maxOutputToken = 1024,
      )
      done.await()
      failure?.let { throw IllegalStateException("Read failed: ${it.message}", it) }
      Result(text.toString(), first, last ?: (SystemClock.elapsedRealtime() - tapped))
    }
  }
}
