package io.github.johnrocky.localjson.caller

import com.openai.client.okhttp.OpenAIOkHttpClient
import com.openai.core.jsonMapper
import com.openai.errors.OpenAIServiceException
import com.openai.models.ResponseFormatJsonSchema
import com.openai.models.chat.completions.ChatCompletionCreateParams
import java.net.ConnectException
import java.net.Proxy
import java.time.Duration
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

internal const val BASE_URL = "http://127.0.0.1:8080/v1"

@Serializable
internal data class Expense(
    val merchant: String,
    val date: String,
    val total: Double,
    val currency: String,
    val category: String,
)

internal data class Outcome(
    val raw: String? = null,
    val expense: Expense? = null,
    val error: String? = null,
)

private val extractionInstruction = """
    Extract the expense from the last note as JSON with the fields merchant, date (YYYY-MM-DD), total (a number), currency and category (meals, travel, lodging, office or other).
    Copy the merchant's name and the total amount exactly as written in the note; do not add or compute anything. No markdown.
    Write compact JSON with no spaces outside strings, like {"merchant":"Juniper Spoon","date":"2026-01-31","total":12.5,"currency":"USD","category":"meals"}.
""".trimIndent()

private val expenseSchema = """
    {
      "type": "object",
      "properties": {
        "merchant": {"type": "string"},
        "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
        "total": {"type": "number"},
        "currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "GBP"]},
        "category": {"type": "string", "enum": ["meals", "travel", "lodging", "office", "other"]}
      },
      "required": ["merchant", "date", "total", "currency", "category"],
      "additionalProperties": false
    }
""".trimIndent()

private fun expenseFormat(): ResponseFormatJsonSchema {
    val schema = jsonMapper().readValue(expenseSchema, ResponseFormatJsonSchema.JsonSchema.Schema::class.java)
    val definition = ResponseFormatJsonSchema.JsonSchema.builder()
        .name("expense")
        .strict(true)
        .schema(schema)
        .build()
    return ResponseFormatJsonSchema.builder().jsonSchema(definition).build()
}

private fun parseExpense(raw: String): Outcome = try {
    Outcome(raw, Json.decodeFromString<Expense>(raw))
} catch (error: IllegalArgumentException) {
    val reason = error.message?.substringBefore('\n')?.take(80) ?: "Expected an expense object."
    Outcome(raw, error = "The answer is not valid JSON: $reason")
}

private fun apiError(status: Int, readMessage: () -> String?): Outcome {
    val detail = runCatching(readMessage).getOrNull()?.takeIf { it.isNotBlank() } ?: status.toString()
    return Outcome(error = "The local API answered with an error: $detail")
}

internal fun requestExpense(note: String): Outcome = try {
    val params = ChatCompletionCreateParams.builder()
        .model("lfm3-omni-2b")
        .addUserMessage("$extractionInstruction\n\nNote: $note")
        .responseFormat(expenseFormat())
        .temperature(0.0)
        .maxTokens(200L)
        .build()
    val client = OpenAIOkHttpClient.builder()
        .baseUrl(BASE_URL)
        .apiKey("local")
        .proxy(Proxy.NO_PROXY)
        .followRedirects(false)
        .maxRetries(0)
        .timeout(Duration.ofMinutes(10))
        .build()
    try {
        client.chat().completions().withRawResponse().create(params).use { response ->
            if (response.statusCode() == 200) {
                val choice = response.parse().choicesOrThrow().firstOrNull()
                parseExpense(choice?.messageOrThrow()?.content()?.orElse("").orEmpty())
            } else {
                // The SDK also accepts other 2xx responses.
                apiError(response.statusCode()) {
                    jsonMapper().readTree(response.body())?.get("error")?.get("message")?.textValue()
                }
            }
        }
    } finally {
        client.close()
    }
} catch (error: OpenAIServiceException) {
    // The SDK unwraps the server's "error" object.
    apiError(error.statusCode()) {
        error.body().asObject().orElse(emptyMap())["message"]?.asString()?.orElse("")
    }
} catch (error: Exception) {
    if (generateSequence<Throwable>(error) { it.cause }.any { it is ConnectException }) {
        Outcome(error = "Local JSON API is not running on this phone. Open it and press Start server.")
    } else {
        Outcome(error = "Could not read the local API response.")
    }
}
