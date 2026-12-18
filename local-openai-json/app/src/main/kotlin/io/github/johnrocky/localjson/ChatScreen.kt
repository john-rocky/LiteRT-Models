package io.github.johnrocky.localjson

import android.database.ContentObserver
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp

@Composable
private fun airplaneMode(): Boolean {
    val resolver = LocalContext.current.contentResolver
    val setting = Settings.Global.AIRPLANE_MODE_ON
    fun read() = Settings.Global.getInt(resolver, setting, 0) != 0
    var enabled by remember { mutableStateOf(read()) }
    DisposableEffect(resolver) {
        val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) { enabled = read() }
        }
        resolver.registerContentObserver(Settings.Global.getUriFor(setting), false, observer)
        onDispose { resolver.unregisterContentObserver(observer) }
    }
    return enabled
}

@Composable
fun ChatScreen(
    vm: DemoViewModel,
    enabled: Boolean,
    server: ServerStatus,
    modelReady: Boolean,
    start: () -> Unit,
    modelInfo: @Composable () -> Unit,
) {
    val airplane = airplaneMode()
    val list = rememberLazyListState()
    val bubbles = vm.bubbles
    val url = server.url
    val diff = """
        - OpenAIOkHttpClient.builder().apiKey(System.getenv("OPENAI_API_KEY"))
        + OpenAIOkHttpClient.builder().baseUrl("$url/v1").apiKey("local")
    """.trimIndent()
    LaunchedEffect(bubbles, vm.chatError) {
        if (bubbles.isNotEmpty() || vm.chatError != null) {
            list.scrollToItem(2 + bubbles.size + if (vm.chatError != null) 1 else 0)
        }
    }
    Column(Modifier.fillMaxSize()) {
        LazyColumn(
            state = list, modifier = Modifier.weight(1f), verticalArrangement = Even,
            contentPadding = PaddingValues(bottom = 12.dp),
        ) {
            item { Code(diff, scroll = true) }
            item {
                Panel {
                    Heading("Server")
                    ServerControl(server, modelReady, start)
                    val mode = if (airplane) "On" else "Off"
                    Text("Airplane mode $mode", style = MaterialTheme.typography.labelLarge)
                }
            }
            item { modelInfo() }
            items(bubbles) { bubble ->
                val user = bubble.turn.role == "user"
                Box(Modifier.fillMaxWidth(), contentAlignment = if (user) Alignment.CenterEnd else Alignment.CenterStart) {
                    Surface(
                        color = if (user) Mint else Color.White,
                        shape = RoundedCornerShape(16.dp), modifier = Modifier.fillMaxWidth(0.92f),
                    ) {
                        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(if (user) "You" else "Assistant", color = Teal, style = MaterialTheme.typography.labelLarge)
                            SelectionContainer { Text(bubble.turn.text) }
                            bubble.expense?.getOrNull()?.let { ExpenseTable(it) }
                            bubble.expense?.exceptionOrNull()?.let { Problem("Parse error: ${it.description()}") }
                        }
                    }
                }
            }
            vm.chatError?.let { message -> item { Problem(message) } }
        }
        HorizontalDivider()
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text("Typed reply", style = MaterialTheme.typography.labelLarge)
            Spacer(Modifier.width(6.dp))
            Switch(vm.typed, { vm.typed = it }, enabled = !vm.sending)
            if (vm.typed) {
                TextButton(onClick = { vm.draft = samples.first().note }, enabled = !vm.sending) { Text("Sample") }
            }
            Spacer(Modifier.weight(1f))
            TextButton(onClick = vm::clearChat, enabled = !vm.sending) { Text("Clear") }
        }
        Row(
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(bottom = 12.dp),
        ) {
            OutlinedTextField(
                vm.draft, { vm.draft = it }, Modifier.weight(1f), enabled = !vm.sending,
                placeholder = { Text(if (vm.typed) "Expense note" else "Message") }, maxLines = 4,
            )
            Button(
                onClick = { vm.send(server) }, enabled = enabled && server.on && vm.draft.isNotBlank(),
            ) { Text(if (vm.sending) "Sending…" else "Send") }
        }
    }
}
