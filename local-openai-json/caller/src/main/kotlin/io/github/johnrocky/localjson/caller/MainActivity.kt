package io.github.johnrocky.localjson.caller

import android.content.Intent
import android.content.pm.ApplicationInfo
import android.os.Bundle
import android.view.WindowInsetsController
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val DEFAULT_NOTE =
    "Lunch with two clients at Blue Fern Cafe on Dec 3 2026, two lattes and a club sandwich, 18.40 USD with tax."

// These are the same example notes as the server app's Typed JSON screen.
private val exampleNotes = listOf(
    "Lunch" to "Lunch with two clients at Blue Fern Cafe on Dec 3 2026, two lattes and a club sandwich, 18.40 USD with tax.",
    "Train" to "On 14 March 2026 I paid North Rail 64.50 EUR for a train ticket. Category: travel.",
    "Hotel" to "One night of lodging at Maple Hotel on July 9, 2026 cost 14800 JPY including tax.",
    "Office" to "Office supplies from Paper Lane on 22 April 2025. Printer paper and pens, total 27.95 GBP. Category: office.",
    "Other" to "Paid 12.00 USD to Green Leaf on January 5, 2026 for a houseplant. File under other.",
)

internal class CallerViewModel : ViewModel() {
    var note by mutableStateOf(DEFAULT_NOTE)
        private set
    var running by mutableStateOf(false)
        private set
    var result by mutableStateOf<Outcome?>(null)
        private set
    private var noteRevision = 0

    fun replaceNote(text: String) {
        if (note == text) return
        note = text
        noteRevision++
        result = null
    }

    fun fillForm() {
        if (running || note.isBlank()) return
        val input = note
        val revision = noteRevision
        running = true
        result = null
        viewModelScope.launch {
            try {
                val answer = withContext(Dispatchers.IO) { requestExpense(input) }
                if (noteRevision == revision) result = answer
            } finally {
                running = false
            }
        }
    }
}

class MainActivity : ComponentActivity() {
    private val vm by viewModels<CallerViewModel>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) applyDebugNote(intent)
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Color(0xFF006859))) { Caller(vm) }
        }
        // After setContent: the window has its decor view now, so insetsController can be read.
        // Dark status bar icons on the light background (time, airplane mode, battery stay readable).
        window.insetsController?.setSystemBarsAppearance(
            WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS, WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS,
        )
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        applyDebugNote(intent)
    }

    private fun applyDebugNote(intent: Intent) {
        if ((applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            intent.getStringExtra("note")?.let(vm::replaceNote)
        }
    }
}

@Composable
private fun Caller(vm: CallerViewModel) {
    val result = vm.result
    val expense = result?.expense
    val scroll = rememberScrollState()
    // Bring the filled form into view once an answer has been parsed.
    LaunchedEffect(expense) { if (expense != null) scroll.animateScrollTo(scroll.maxValue) }
    Surface(Modifier.fillMaxSize(), color = Color(0xFFF3F6F5), contentColor = Color(0xFF112C35)) {
        Column(
            Modifier.safeDrawingPadding().imePadding().verticalScroll(scroll).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column {
                Text("Expense form", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                Text(
                    "OpenAI SDK · baseUrl $BASE_URL",
                    fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall,
                )
            }
            Section("Note") {
                OutlinedTextField(
                    value = vm.note, onValueChange = vm::replaceNote, minLines = 3, maxLines = 6,
                    modifier = Modifier.fillMaxWidth(), textStyle = MaterialTheme.typography.titleLarge,
                )
                Row(
                    Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    exampleNotes.forEach { (label, note) ->
                        FilterChip(
                            selected = vm.note == note, onClick = { vm.replaceNote(note) }, label = { Text(label) },
                        )
                    }
                }
            }
            Button(
                onClick = vm::fillForm, modifier = Modifier.fillMaxWidth(),
                enabled = !vm.running && vm.note.isNotBlank(),
            ) {
                Text(
                    if (vm.running) "Asking the phone's model…" else "Fill the form",
                    style = MaterialTheme.typography.titleMedium,
                )
            }
            if (vm.running) LinearProgressIndicator(Modifier.fillMaxWidth())
            result?.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            Section("Model output") {
                val raw = result?.raw
                val display = remember(raw) { raw?.withJsonWrapPoints() ?: "—" }
                SelectionContainer {
                    Text(display, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall)
                }
            }
            Section("Expense") {
                Field("Merchant", expense?.merchant)
                Field("Date", expense?.date)
                Field("Total", expense?.let { String.format(Locale.US, "%.2f", it.total) })
                Field("Currency", expense?.currency)
                Field("Category", expense?.category)
            }
        }
    }
}

private fun String.withJsonWrapPoints(): String = buildString(length) {
    var inString = false
    var escaped = false
    for (char in this@withJsonWrapPoints) {
        append(char)
        if (inString) {
            when {
                escaped -> escaped = false
                char == '\\' -> escaped = true
                char == '"' -> inString = false
            }
        } else {
            when (char) {
                '"' -> inString = true
                ',', ':' -> append('\u200B')
            }
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = Color.White)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                title, style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary,
            )
            content()
        }
    }
}

@Composable
private fun Field(label: String, value: String?) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.padding(end = 12.dp))
        Text(value ?: "—", Modifier.weight(1f), textAlign = TextAlign.End, style = MaterialTheme.typography.titleLarge)
    }
}
