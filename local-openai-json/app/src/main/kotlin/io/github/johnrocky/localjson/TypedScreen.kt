package io.github.johnrocky.localjson

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

private val expenseClass = """
    @Serializable
    data class Expense(
        val merchant: String,
        val date: String,
        val total: Double,
        val currency: String,
        val category: String,
    )
""".trimIndent()

private val constrainedExample = """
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
""".trimIndent()

@Composable
fun TypedScreen(vm: DemoViewModel, enabled: Boolean, modelInfo: @Composable () -> Unit) {
    var selected by remember { mutableIntStateOf(0) }
    val runs = vm.runs
    val batch = vm.planned > 1
    val list = rememberLazyListState()
    LaunchedEffect(runs.isNotEmpty()) {
        if (runs.isNotEmpty()) list.animateScrollToItem(3)
    }
    LazyColumn(
        state = list,
        modifier = Modifier.fillMaxSize(),
        verticalArrangement = Even,
        contentPadding = PaddingValues(bottom = 24.dp),
    ) {
        item { Text("The model must answer with this schema. Kotlin parses it into Expense.") }
        item { modelInfo() }
        item {
            Panel {
                Heading("Expense note")
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    samples.forEach { sample ->
                        FilterChip(
                            selected = vm.note == sample.note, onClick = { vm.note = sample.note },
                            label = { Text(sample.label) }, enabled = !vm.running,
                        )
                    }
                }
                OutlinedTextField(
                    vm.note, { vm.note = it }, Modifier.fillMaxWidth(),
                    enabled = !vm.running, minLines = 3, maxLines = 6,
                )
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Schema constraint", Modifier.weight(1f))
                    Switch(vm.constraint, { vm.constraint = it }, enabled = !vm.running)
                }
                Button(
                    onClick = { selected = 0; vm.runSamples(false) },
                    enabled = enabled && vm.note.isNotBlank(), modifier = Modifier.fillMaxWidth(),
                ) { Text("Run once") }
                OutlinedButton(
                    onClick = { selected = 0; vm.runSamples(true) },
                    enabled = enabled, modifier = Modifier.fillMaxWidth(),
                ) { Text("Run all 5 samples ×2") }
                Text("2 passes · 5 notes each · 10 runs", style = MaterialTheme.typography.labelSmall)
                if (vm.running) Text("Running ${(runs.size + 1).coerceAtMost(vm.planned)}/${vm.planned}…")
                vm.runError?.let { Problem(it) }
            }
        }
        if (runs.isNotEmpty()) {
            if (batch) item {
                Panel {
                    Heading("Parsed ${runs.count { it.output.parsed.isSuccess }}/${runs.size} · All fields right ${runs.count { it.right }}/${runs.size}")
                    Text("Choose a run to inspect its output.", style = MaterialTheme.typography.bodySmall)
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        runs.forEachIndexed { index, run ->
                            FilterChip(
                                selected = selected == index, onClick = { selected = index },
                                label = { Text("${index + 1} · ${run.label} ${if (run.right) "✓" else "✗"}") },
                            )
                        }
                    }
                }
            }
            item {
                val run = runs.getOrElse(selected) { runs.first() }
                Panel {
                    Heading(run.label)
                    Text("Raw model text")
                    Code(run.output.raw)
                    run.output.parsed.getOrNull()?.let { ExpenseTable(it, run.expected) }
                    run.output.parsed.exceptionOrNull()?.let { Problem("Parse error: ${it.description()}") }
                    if (LocalContext.current.isDebuggable) {
                        val last = runs.last()
                        Text("Backend: ${last.output.backend}", style = MaterialTheme.typography.labelMedium)
                    }
                }
            }
        }
        item {
            Panel {
                Heading("JSON Schema")
                Code(expenseSchema, scroll = true)
                Heading("Kotlin data class")
                Code(expenseClass, scroll = true)
            }
        }
        item {
            Panel {
                Heading("Constrained decoding · Kotlin")
                Code(constrainedExample, scroll = true)
            }
        }
    }
}

@Composable
fun ExpenseTable(expense: Expense, answer: Expense? = null) {
    Heading("Expense")
    expense.fields(answer).forEach { field ->
        HorizontalDivider()
        Row(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
            Text(field.label, Modifier.weight(0.85f), style = MaterialTheme.typography.bodyMedium)
            Column(Modifier.weight(1.35f)) {
                Text(field.value, fontWeight = FontWeight.Medium)
                if (field.correct == false) Text("Expected ${field.expected}", style = MaterialTheme.typography.bodySmall)
            }
            if (field.correct != null) {
                Text(if (field.correct) "✓" else "✗", color = if (field.correct) Teal else MaterialTheme.colorScheme.error)
            }
        }
    }
}
