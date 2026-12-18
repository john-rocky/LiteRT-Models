package io.github.johnrocky.localjson

import com.openai.client.okhttp.OpenAIOkHttpClient
import com.openai.core.jsonMapper
import com.openai.errors.OpenAIServiceException
import com.openai.models.ResponseFormatJsonSchema
import com.openai.models.chat.completions.ChatCompletionCreateParams
import java.net.Proxy
import java.time.Duration
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private fun expenseFormat(): ResponseFormatJsonSchema {
    val schema = jsonMapper().readValue(expenseSchema, ResponseFormatJsonSchema.JsonSchema.Schema::class.java)
    val definition = ResponseFormatJsonSchema.JsonSchema.builder()
        .name("expense")
        .strict(true)
        .schema(schema)
        .build()
    return ResponseFormatJsonSchema.builder().jsonSchema(definition).build()
}

suspend fun sdkReply(
    server: ServerStatus,
    history: List<Turn>,
    typed: Boolean,
    publish: (String) -> Unit,
): String = withContext(Dispatchers.IO) {
    val builder = ChatCompletionCreateParams.builder().model(MODEL_ID)
    if (typed) builder.addSystemMessage(extractionInstruction).responseFormat(expenseFormat())
    for (turn in history) {
        if (turn.role == "user") builder.addUserMessage(turn.text)
        else builder.addAssistantMessage(turn.text)
    }
    val params = builder.build()
    val client = OpenAIOkHttpClient.builder()
        .baseUrl("${server.url}/v1")
        .apiKey("local")
        .proxy(Proxy.NO_PROXY)
        .followRedirects(false)
        .timeout(Duration.ofMinutes(10))
        .maxRetries(0)
        .build()
    try {
        val api = client.chat().completions()
        val text = StringBuilder()
        fun nonStreaming(): String =
            api.create(params).choicesOrThrow().first().messageOrThrow().content().orElse("")

        try {
            api.createStreaming(params).use { response ->
                for (chunk in response.stream().iterator()) {
                    for (choice in chunk.choicesOrThrow()) {
                        val delta = choice.deltaOrThrow().content().orElse("")
                        if (delta.isNotEmpty()) {
                            text.append(delta)
                            withContext(Dispatchers.Main) { publish(text.toString()) }
                        }
                    }
                }
            }
            text.toString()
        } catch (unsupported: UnsupportedOperationException) {
            if (text.isNotEmpty()) throw unsupported
            nonStreaming()
        } catch (unsupported: LinkageError) {
            if (text.isNotEmpty()) throw unsupported
            nonStreaming()
        }
    } catch (error: OpenAIServiceException) {
        throw IllegalStateException("HTTP ${error.statusCode()} · ${error.description()}", error)
    } finally {
        client.close()
    }
}
