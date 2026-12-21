package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import java.io.File
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors

internal object ModelHost {
  const val TAG = "VectorRedraw"
  private const val SIZE = 3458793472L
  private const val SHA256 = "47acb0dbf79cf276b881834627530bc4b7ede34e1e937535b673f7d03554331c"
  private const val PROMPT = "<image_soft_token> SVG:"

  val worker = Executors.newSingleThreadExecutor()
  private var loaded: LoadedEngine? = null
  private data class LoadedEngine(val owner: Any, val file: VerifiedModelFile, val engine: Engine)

  fun redraw(
    owner: Any,
    modelFiles: ModelFiles,
    cacheDir: File,
    png: ByteArray,
    tappedAt: Long,
    onVerified: () -> Unit,
    onSnapshot: (SvgSnapshot) -> Unit,
  ): SvgDocument {
    var firstShapeAt: Long? = null
    try {
      val verified = modelFiles.verify(SIZE, SHA256)
      onVerified()
      val current = loaded
      val engine = if (current != null && current.owner === owner && current.file == verified) {
        Log.i(TAG, "engine_start=0.000 s (reused)")
        current.engine
      } else {
        closeEngine()
        val cache = File(cacheDir, "${ModelFiles.DIRECTORY}/$SHA256")
        check(cache.isDirectory || cache.mkdirs()) { "Could not create the model cache directory." }
        val started = SystemClock.elapsedRealtimeNanos()
        val newEngine = Engine(
          EngineConfig(
            modelPath = verified.path,
            backend = Backend.CPU(threadCount = 4),
            visionBackend = Backend.CPU(threadCount = 4),
            maxNumTokens = 8192,
            maxNumImages = 1,
            cacheDir = cache.absolutePath,
          ),
        )
        try {
          newEngine.initialize()
        } catch (failure: Throwable) {
          runCatching { newEngine.close() }
          throw failure
        } finally {
          Log.i(TAG, "engine_start=${seconds(SystemClock.elapsedRealtimeNanos() - started)}")
        }
        loaded = LoadedEngine(owner, verified, newEngine)
        newEngine
      }
      val result = engine.createConversation(ConversationConfig()).use { conversation ->
        val done = CountDownLatch(1)
        val reply = StreamingSvg()
        var failure: Throwable? = null
        val contents = Contents.of(Content.ImageBytes(png), Content.Text(PROMPT))
        conversation.sendMessageAsync(
          contents,
          object : MessageCallback {
            override fun onMessage(message: Message) {
              if (failure != null) return
              try {
                for (content in message.contents.contents) {
                  if (content is Content.Text && reply.append(content.text)) {
                    if (firstShapeAt == null && reply.shapeCount > 0) {
                      firstShapeAt = SystemClock.elapsedRealtimeNanos()
                      Log.i(TAG, "first_shape=${seconds(firstShapeAt - tappedAt)}")
                    }
                    onSnapshot(reply.snapshot)
                  }
                }
              } catch (error: Throwable) {
                failure = error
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
          maxOutputToken = 7000,
        )
        done.await()
        failure?.let { throw IllegalStateException("Redraw failed: ${it.message ?: "Model error."}", it) }
        reply.document()
      }
      return result
    } catch (failure: Throwable) {
      runCatching { closeEngine() }.onFailure { failure.addSuppressed(it) }
      throw failure
    } finally {
      if (firstShapeAt == null) Log.i(TAG, "first_shape=n/a")
      Log.i(TAG, "total=${seconds(SystemClock.elapsedRealtimeNanos() - tappedAt)}")
    }
  }

  fun release(owner: Any) {
    worker.execute {
      if (loaded?.owner === owner) {
        runCatching { closeEngine() }.onFailure { Log.e(TAG, "Could not close the engine.", it) }
      }
    }
  }

  private fun closeEngine() {
    val engine = loaded?.engine
    loaded = null
    engine?.close()
  }

  private fun seconds(nanos: Long) = String.format(Locale.US, "%.3f s", nanos / 1e9)
}
