package io.github.johnrocky.localjson

import android.content.Context
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationCall
import io.ktor.server.request.path
import io.ktor.server.request.receiveText
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*

private val wire = Json { ignoreUnknownKeys = true }

@Serializable
private data class InputMessage(val role: String, val content: JsonElement) {
    fun turn(): Turn {
        require(role in listOf("user", "system", "assistant")) { "Unsupported role: $role" }
        val text = when (content) {
            is JsonArray -> content.joinToString("") { part ->
                val obj = part.jsonObject
                require(obj["type"] == JsonPrimitive("text")) { "Only text parts are supported" }
                obj["text"].stringContent()
            }
            else -> content.stringContent()
        }
        return Turn(role, text)
    }

    private fun JsonElement?.stringContent(): String {
        require(this is JsonPrimitive && isString) { "Expected text as a string" }
        return this.content
    }
}

@Serializable
private data class ChatRequest(
    val model: String = MODEL_ID,
    val messages: List<InputMessage>,
    val stream: Boolean = false,
    @SerialName("response_format") val format: JsonObject? = null,
    val temperature: Double = 0.0,
    @SerialName("top_p") val topP: Double = 1.0,
    @SerialName("max_tokens") val maxTokens: Int = 512,
    val seed: Int = 0,
) {
    fun generation(): Generation {
        require(temperature.isFinite() && temperature >= 0) { "Invalid temperature" }
        require(topP in 0.0..1.0) { "top_p must be between 0 and 1" }
        require(maxTokens > 0) { "max_tokens must be positive" }
        val turns = messages.map { it.turn() }
        val system = turns.filter { it.role == "system" }.joinToString("\n") { it.text }.ifEmpty { null }
        val chat = turns.filter { it.role != "system" }
        require(chat.lastOrNull()?.role == "user") { "The last chat message must be from the user" }
        val schema = if (format == null) null else when (format["type"]?.jsonPrimitive?.content) {
            "text" -> null
            "json_object" -> """{"type":"object"}"""
            "json_schema" -> requireNotNull(format["json_schema"]?.jsonObject?.get("schema") as? JsonObject) {
                "response_format.json_schema.schema must be an object"
            }.toString()
            else -> throw IllegalArgumentException("Unsupported response_format")
        }
        val instruction = if (schema == null) system else {
            // Work around LiteRT-LM#3510 for byte-level BPE tokenizers.
            listOfNotNull(system, "Write compact JSON with no spaces outside strings.").joinToString("\n")
        }
        return Generation(
            instruction, chat.dropLast(1), chat.last().text,
            schema, temperature, topP, seed, maxTokens,
        )
    }
}

private class Completion(private val model: String) {
    private val id = "chatcmpl-" + UUID.randomUUID()
    private val created = System.currentTimeMillis() / 1000

    fun json(text: String? = null, first: Boolean = false, done: Boolean = false, answer: Answer? = null) =
        buildJsonObject {
            put("id", id)
            put("created", created)
            put("model", model)
            put("object", if (answer == null) "chat.completion.chunk" else "chat.completion")
            putJsonArray("choices") {
                addJsonObject {
                    put("index", 0)
                    put("finish_reason", if (done || answer != null) JsonPrimitive("stop") else JsonNull)
                    putJsonObject(if (answer == null) "delta" else "message") {
                        if (first || answer != null) put("role", "assistant")
                        (answer?.text ?: text)?.let { put("content", it) }
                    }
                }
            }
            answer?.usage?.let {
                putJsonObject("usage") {
                    put("prompt_tokens", it.prompt)
                    put("completion_tokens", it.completion)
                    put("total_tokens", it.prompt + it.completion)
                }
            }
        }.toString()
}

private class BadRequest(cause: Throwable) : Exception(cause.description(), cause)

private fun errorBody(error: Throwable) = buildJsonObject {
    putJsonObject("error") {
        put("message", error.description())
        put("type", if (error is BadRequest) "invalid_request_error" else "server_error")
        put("code", when (error) {
            is BadRequest -> "invalid_request"
            is MissingModel -> "model_not_found"
            is ModelLoadFailure -> "engine_load_failed"
            else -> "generation_failed"
        })
    }
}.toString()

private suspend fun ApplicationCall.streamAnswer(context: Context, request: Generation, result: Completion) =
    coroutineScope {
        val parts = Channel<String>(Channel.UNLIMITED)
        launch {
            try {
                ModelRuntime.complete(context, request) { parts.trySend(it).getOrThrow() }
                parts.close()
            } catch (failure: Throwable) {
                parts.close(failure)
            }
        }
        // Wait for inference to start before committing HTTP 200, including on a cold load.
        val first = parts.receiveCatching()
        first.exceptionOrNull()?.let { throw it }
        respondTextWriter(ContentType.Text.EventStream, HttpStatusCode.OK) {
            fun event(data: String) {
                write("data: $data\n\n")
                flush()
            }
            event(result.json(first.getOrNull(), first = true))
            while (true) {
                val part = parts.receiveCatching()
                if (part.isClosed) {
                    val failure = part.exceptionOrNull()
                    event(if (failure == null) result.json(done = true) else errorBody(failure))
                    break
                }
                event(result.json(part.getOrThrow()))
            }
            event("[DONE]")
        }
    }

private suspend fun ApplicationCall.logged(block: suspend (ApplicationCall) -> Unit) {
    val port = request.local.remotePort
    val path = request.path()
    try {
        block(this)
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Throwable) {
        if (!response.isCommitted) {
            val status = when (failure) {
                is BadRequest -> HttpStatusCode.BadRequest
                is MissingModel, is ModelLoadFailure -> HttpStatusCode.ServiceUnavailable
                else -> HttpStatusCode.InternalServerError
            }
            respondText(errorBody(failure), ContentType.Application.Json, status)
        }
    } finally {
        ServerState.record(port, path, response.status()?.value)
    }
}

fun Application.chatApi(context: Context) {
    routing {
        get("/v1/models") {
            call.logged { http ->
                http.respondText(
                    """{"object":"list","data":[{"id":"$MODEL_ID","object":"model","owned_by":"local"}]}""",
                    ContentType.Application.Json,
                    HttpStatusCode.OK,
                )
            }
        }
        post("/v1/chat/completions") {
            call.logged { http ->
                val body = http.receiveText()
                val input: ChatRequest
                val request: Generation
                try {
                    input = wire.decodeFromString<ChatRequest>(body)
                    android.util.Log.i("LocalJsonApi", "Requested model: ${input.model}")
                    request = input.generation()
                } catch (failure: IllegalArgumentException) {
                    throw BadRequest(failure)
                }
                val result = Completion(input.model)
                if (input.stream) {
                    http.streamAnswer(context, request, result)
                } else {
                    val answer = ModelRuntime.complete(context, request)
                    http.respondText(result.json(answer = answer), ContentType.Application.Json, HttpStatusCode.OK)
                }
            }
        }
    }
}
