package io.github.johnrocky.localjson

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json

data class Run(
    val label: String,
    val expected: Expense?,
    val output: Extraction,
) {
    val right = expected != null &&
        output.parsed.getOrNull()?.fields(expected)?.all { it.correct == true } == true
}

data class Bubble(val turn: Turn, val expense: Result<Expense>? = null)

class DemoViewModel(
    private val app: Application,
    private val maxTokens: Int,
    initialConstraint: Boolean,
) : AndroidViewModel(app) {
    var note by mutableStateOf(samples.first().note)
    var constraint by mutableStateOf(initialConstraint)
    var runs by mutableStateOf<List<Run>>(emptyList())
        private set
    var planned by mutableStateOf(0)
        private set
    var runError by mutableStateOf<String?>(null)
        private set
    var running by mutableStateOf(false)
        private set

    var draft by mutableStateOf("")
    var typed by mutableStateOf(false)
    var bubbles by mutableStateOf<List<Bubble>>(emptyList())
        private set
    var sending by mutableStateOf(false)
        private set
    var chatError by mutableStateOf<String?>(null)
        private set
    private var restoreDraftOnSendFailure = true

    val busy get() = running || sending

    fun applyDebugDraft(text: String) {
        draft = text
        restoreDraftOnSendFailure = false
    }

    fun runSamples(batch: Boolean) {
        if (busy || ModelRuntime.model.value.busy || !ModelStore.isReady) return
        val inputs = if (batch) List(2) { samples }.flatten().map { it.note } else listOf(note)
        val constrained = constraint
        planned = inputs.size
        running = true
        runError = null
        runs = emptyList()
        viewModelScope.launch {
            try {
                for (input in inputs) {
                    val sample = samples.firstOrNull { it.note == input }
                    val output = ModelRuntime.extract(app, input, constrained, maxTokens)
                    runs = runs + Run(sample?.label ?: "Custom note", sample?.expected, output)
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Throwable) {
                runError = error.description()
            } finally {
                running = false
            }
        }
    }

    fun send(server: ServerStatus) {
        if (busy || ModelRuntime.model.value.busy || draft.isBlank() || !server.on) return
        val original = bubbles
        val user = Turn("user", draft)
        val history = original.map { it.turn } + user
        val requestTyped = typed
        draft = ""
        restoreDraftOnSendFailure = true
        chatError = null
        sending = true
        val pending = original + Bubble(user)
        bubbles = pending
        viewModelScope.launch {
            try {
                val text = sdkReply(server, history, requestTyped) {
                    bubbles = pending + Bubble(Turn("assistant", it))
                }
                val parsed = if (requestTyped) runCatching { Json.decodeFromString<Expense>(text) } else null
                bubbles = pending + Bubble(Turn("assistant", text), parsed)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Throwable) {
                bubbles = original
                if (restoreDraftOnSendFailure) draft = user.text
                chatError = error.description()
            } finally {
                sending = false
            }
        }
    }

    fun clearChat() {
        if (!sending) {
            bubbles = emptyList()
            chatError = null
        }
    }
}
