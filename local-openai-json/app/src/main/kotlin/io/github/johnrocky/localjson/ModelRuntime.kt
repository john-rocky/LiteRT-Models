package io.github.johnrocky.localjson

import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json

const val MODEL_ID = "lfm3-omni-2b"

class MissingModel(path: String) : Exception("Model file not found: $path")
class ModelLoadFailure(message: String) : Exception(message)

fun Throwable.description() = message ?: javaClass.simpleName

data class ModelState(
    val busy: Boolean = false,
    val status: String = "Loads on first request",
    val failure: String? = null,
)

data class Turn(val role: String, val text: String)
data class Generation(
    val system: String?,
    val history: List<Turn>,
    val prompt: String,
    val schema: String?,
    val temperature: Double,
    val topP: Double,
    val seed: Int,
    val maxTokens: Int,
)

data class Usage(val prompt: Int, val completion: Int)
data class Answer(val text: String, val usage: Usage?)

@OptIn(ExperimentalApi::class)
object ModelRuntime {
    private val lock = Mutex()
    private val state = MutableStateFlow(ModelState())
    val model = state.asStateFlow()
    private var engine: Engine? = null

    private fun load(context: Context): Engine {
        val file = ModelStore.location(context)
        if (!ModelStore.isReady || !file.isFile) throw MissingModel(file.absolutePath)
        engine?.let { return it }
        state.value = ModelState(busy = true, status = "Loading model…")
        ExperimentalFlags.enableBenchmark = true

        fun initialize(backend: Backend): Engine {
            val config = EngineConfig(
                modelPath = file.absolutePath,
                backend = backend,
                cacheDir = context.cacheDir.absolutePath,
            )
            return Engine(config).also { it.initialize() }
        }

        val ready = try {
            initialize(Backend.GPU())
        } catch (gpu: Throwable) {
            try {
                initialize(Backend.CPU())
            } catch (cpu: Throwable) {
                val detail = "GPU: ${gpu.description()}\nCPU: ${cpu.description()}"
                state.value = ModelState(true, "Model failed to load", detail)
                throw ModelLoadFailure(detail)
            }
        }
        engine = ready
        state.value = ModelState(true, "Backend: ${ready.engineConfig.backend.name}")
        return ready
    }

    private suspend fun <T> generate(context: Context, block: suspend (Engine) -> T): T =
        withContext(Dispatchers.IO) {
            lock.withLock {
                state.value = state.value.copy(busy = true)
                try {
                    block(load(context.applicationContext))
                } finally {
                    state.value = state.value.copy(busy = false)
                }
            }
        }

    suspend fun extract(context: Context, note: String, constrained: Boolean, maxTokens: Int) = generate(context) { engine ->
        val prompt = "$extractionInstruction\n\nNote: $note"
        val schema = expenseSchema
        val sampler = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0)
        if (constrained) {
            val config = ConversationConfig(
                enableResponseFormat = true,
                samplerConfig = sampler,
                maxOutputToken = maxTokens,
            )
            val raw = engine.createConversation(config).use { chat ->
                chat.sendMessage(
                    prompt,
                    responseFormat = ResponseFormat.json(schema),
                ).toString()
            }
            Extraction(raw, runCatching { Json.decodeFromString<Expense>(raw) }, engine.engineConfig.backend.name)
        } else {
            val config = ConversationConfig(samplerConfig = sampler, maxOutputToken = maxTokens)
            val raw = engine.createConversation(config).use { it.sendMessage(prompt).toString() }
            Extraction(raw, runCatching { Json.decodeFromString<Expense>(raw) }, engine.engineConfig.backend.name)
        }
    }

    suspend fun complete(context: Context, request: Generation, onDelta: ((String) -> Unit)? = null) =
        generate(context) { engine ->
            val greedy = request.temperature == 0.0
            val config = ConversationConfig(
                systemInstruction = request.system?.let { Contents.of(it) },
                initialMessages = request.history.map {
                    if (it.role == "user") Message.user(it.text) else Message.model(it.text)
                },
                samplerConfig = SamplerConfig(
                    topK = if (greedy) 1 else 40,
                    topP = if (greedy) 1.0 else request.topP,
                    temperature = request.temperature,
                    seed = request.seed,
                ),
                maxOutputToken = request.maxTokens,
                enableResponseFormat = request.schema != null,
            )
            val format = request.schema?.let { ResponseFormat.json(it) }
            engine.createConversation(config).use { chat ->
                if (onDelta == null) {
                    val text = chat.sendMessage(request.prompt, responseFormat = format).toString()
                    Answer(text, chat.usage())
                } else {
                    // The JNI callback uses trySend. Fuse an unbounded buffer to avoid dropped text.
                    try {
                        chat.sendMessageAsync(request.prompt, responseFormat = format)
                            .buffer(Channel.UNLIMITED)
                            .collect { message -> message.toString().takeIf { it.isNotEmpty() }?.let(onDelta) }
                    } catch (failure: Throwable) {
                        runCatching { chat.cancelProcess() }
                        throw failure
                    }
                    Answer("", null)
                }
            }
        }

    private fun Conversation.usage(): Usage? = runCatching {
        val info = getBenchmarkInfo()
        if (info.lastPrefillTokenCount > 0 && info.lastDecodeTokenCount >= 0) {
            Usage(info.lastPrefillTokenCount, info.lastDecodeTokenCount)
        } else null
    }.getOrNull()
}
