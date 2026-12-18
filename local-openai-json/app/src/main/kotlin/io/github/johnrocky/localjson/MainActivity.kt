package io.github.johnrocky.localjson

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.WindowInsetsController
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import java.util.Locale

val Ink = Color(0xFF112C35)
val Teal = Color(0xFF006859)
val Mint = Color(0xFFD5F4E9)
val Paper = Color(0xFFF3F6F5)
val Even = Arrangement.spacedBy(12.dp)

internal val Context.isDebuggable: Boolean
    get() = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

class MainActivity : ComponentActivity() {
    private lateinit var vm: DemoViewModel
    private var page by mutableStateOf(Page.HOME)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val debugIntent = if (isDebuggable) intent else null
        val initialPage = when (debugIntent?.getStringExtra("page")) {
            "typed" -> Page.TYPED
            "chat" -> Page.SDK
            else -> Page.HOME
        }
        val maxTokens = debugIntent?.getIntExtra("max_tokens", 0)?.takeIf { it > 0 } ?: 512
        val initialConstraint = debugIntent?.getBooleanExtra("constraint", true) ?: true
        vm = ViewModelProvider(this, viewModelFactory {
            initializer { DemoViewModel(application, maxTokens, initialConstraint) }
        })[DemoViewModel::class.java]
        page = savedInstanceState?.getString("page")?.let(Page::valueOf) ?: initialPage
        if (savedInstanceState == null && debugIntent != null) applyDebugChatExtras(debugIntent)
        ModelStore.prepare(application)
        setContent {
            MaterialTheme(
                colorScheme = lightColorScheme(
                    primary = Teal, onPrimary = Color.White, primaryContainer = Mint,
                    onPrimaryContainer = Ink, background = Paper, onBackground = Ink,
                    surface = Color.White, onSurface = Ink, surfaceVariant = Color(0xFFE3EDEB),
                ),
            ) { Demo(vm, page) { page = it } }
        }
        // After setContent: the window has its decor view now, so insetsController can be read.
        // Dark status bar icons on the light background (time, airplane mode, battery stay readable).
        window.insetsController?.setSystemBarsAppearance(
            WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS, WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS,
        )
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (isDebuggable) applyDebugChatExtras(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString("page", page.name)
    }

    private fun applyDebugChatExtras(intent: Intent) {
        intent.getStringExtra("draft")?.let { draft ->
            vm.applyDebugDraft(draft)
            page = Page.SDK
        }
        if (intent.hasExtra("typed_reply")) {
            vm.typed = intent.getBooleanExtra("typed_reply", vm.typed)
        }
    }
}

private enum class Page(val title: String) {
    HOME("Local JSON API"), TYPED("Typed JSON"), SDK("OpenAI SDK")
}

@Composable
private fun Demo(vm: DemoViewModel, page: Page, openPage: (Page) -> Unit) {
    val context = LocalContext.current
    val status by ServerState.status.collectAsState()
    val model by ModelRuntime.model.collectAsState()
    val preparation by ModelStore.preparation.collectAsState()
    val modelReady = preparation == ModelPreparation.Ready

    var asked by rememberSaveable { mutableStateOf(false) }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        // Start on either outcome, including when the user dismisses the dialog.
        ServerState.start(context)
    }
    val start: () -> Unit = {
        if (ModelStore.isReady) {
            if (!asked && Build.VERSION.SDK_INT >= 33 &&
                context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
            ) {
                asked = true
                permission.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
                ServerState.start(context)
            }
        }
    }

    val enabled = !vm.busy && !model.busy && modelReady
    BackHandler(page != Page.HOME) { openPage(Page.HOME) }
    Surface(color = Paper, modifier = Modifier.fillMaxSize()) {
        Column(Modifier.safeDrawingPadding().imePadding().padding(horizontal = 16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.heightIn(min = 60.dp)) {
                if (page != Page.HOME) TextButton(onClick = { openPage(Page.HOME) }) { Text("‹ Home") }
                Text(page.title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            }
            if (model.busy) {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Text(
                    if (model.status == "Loading model…") model.status else "Generating…",
                    style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(vertical = 6.dp),
                )
            }
            val info: @Composable () -> Unit = { ModelInfo(preparation, model) }
            when (page) {
                Page.HOME -> Column(
                    Modifier.verticalScroll(rememberScrollState()).padding(bottom = 24.dp),
                    verticalArrangement = Even,
                ) {
                    info()
                    ServerCard(context, status, modelReady, start)
                    SceneCard("01", Page.TYPED.title, "Extract an expense and check all five fields.") {
                        openPage(Page.TYPED)
                    }
                    SceneCard("02", Page.SDK.title, "Chat through the phone’s loopback server.") {
                        openPage(Page.SDK)
                    }
                }
                Page.TYPED -> TypedScreen(vm, enabled, info)
                Page.SDK -> ChatScreen(vm, enabled, status, modelReady, start, info)
            }
        }
    }
}

@Composable
fun Panel(content: @Composable ColumnScope.() -> Unit) {
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(18.dp), color = Color.White) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
    }
}

@Composable
fun Heading(text: String) {
    Text(text, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
}

@Composable
fun Problem(message: String) {
    SelectionContainer { Text(message, color = MaterialTheme.colorScheme.error) }
}

@Composable
fun Code(text: String, scroll: Boolean = false) {
    SelectionContainer {
        Box(Modifier.fillMaxWidth().background(Ink, RoundedCornerShape(12.dp)).padding(12.dp)) {
            Text(
                text, color = Mint, fontFamily = FontFamily.Monospace, fontSize = 12.sp, lineHeight = 18.sp,
                modifier = if (scroll) Modifier.horizontalScroll(rememberScrollState()) else Modifier,
            )
        }
    }
}

@Composable
private fun SceneCard(number: String, title: String, copy: String, open: () -> Unit) {
    Surface(
        onClick = open, color = Ink, contentColor = Color.White,
        shape = RoundedCornerShape(18.dp), modifier = Modifier.fillMaxWidth(),
    ) {
        Row(Modifier.padding(18.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(number, fontFamily = FontFamily.Monospace, color = Mint)
            Column(Modifier.weight(1f).padding(horizontal = 14.dp)) {
                Text(title, fontWeight = FontWeight.Bold, fontSize = 20.sp)
                Text(copy, style = MaterialTheme.typography.bodyMedium, color = Mint)
            }
            Text("›", fontSize = 28.sp)
        }
    }
}

@Composable
private fun ModelInfo(preparation: ModelPreparation, model: ModelState) {
    val context = LocalContext.current
    val path = remember(context) { ModelStore.location(context).absolutePath }
    Panel {
        Heading("LFM3-Omni-2B · INT8")
        when (preparation) {
            ModelPreparation.Pending, ModelPreparation.Checking -> Text("Checking model…")
            is ModelPreparation.Downloading -> {
                Text("Downloading model… ${preparation.percent}%")
                Text(
                    String.format(Locale.US, "%,d / %,d bytes", preparation.bytes, ModelStore.SIZE),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            ModelPreparation.Ready -> {
                Text("READY", color = Teal, fontWeight = FontWeight.Bold)
                Text(model.status, color = Teal)
                model.failure?.let { Problem(it) }
            }
            is ModelPreparation.Failed -> {
                Problem(preparation.message)
                Button(onClick = { ModelStore.prepare(context, retry = true) }) { Text("Retry") }
            }
        }
        SelectionContainer {
            Text(path, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
fun ServerControl(status: ServerStatus, modelReady: Boolean, start: () -> Unit, stop: (() -> Unit)? = null) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Text(
            if (status.on) "On · ${status.url}" else if (status.working) "Please wait…" else "Off",
            color = if (status.on) Teal else Ink, modifier = Modifier.weight(1f),
        )
        if (status.on && stop != null) {
            OutlinedButton(onClick = stop) { Text("Stop") }
        } else if (!status.on) {
            Button(onClick = start, enabled = modelReady && !status.working) { Text("Start server") }
        }
    }
    status.error?.let { Problem(it) }
}

@Composable
private fun ServerCard(context: Context, status: ServerStatus, modelReady: Boolean, start: () -> Unit) {
    val log by ServerState.log.collectAsState()
    Panel {
        Heading("Server")
        ServerControl(status, modelReady, start) { ServerState.stop(context) }
        Text("Other apps on this phone can call the server while it’s on.", style = MaterialTheme.typography.bodySmall)
        HorizontalDivider()
        Text("Recent requests · ${log.size}/20", style = MaterialTheme.typography.labelLarge)
        if (log.isEmpty()) Text("No requests yet", style = MaterialTheme.typography.bodySmall)
        else Code(log.joinToString("\n"), scroll = true)
    }
}
