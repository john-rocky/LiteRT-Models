@file:OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)

package io.github.johnrocky.tinytools

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Bundle
import android.text.InputType
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.platform.InterceptPlatformTextInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.intl.LocaleList
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import kotlinx.coroutines.delay
import java.time.LocalDate
import java.util.Locale
import kotlin.system.exitProcess

internal val Paper = Color(0xFFF6F5F0)
internal val Ink = Color(0xFF1B1C1A)
internal val White = Color.White
internal val Yellow = Color(0xFFFFD54A)

internal val Kind.colour get() = when (this) {
    Kind.TIMER -> Color(0xFFD9481F)
    Kind.COUNTDOWN -> Color(0xFF6A3FB0)
    Kind.CHOOSER -> Color(0xFF0B6E4F)
    Kind.COUNTER -> Color(0xFF8A5A12)
    Kind.TOTAL -> Color(0xFF0B7A53)
    Kind.CALCULATOR -> Color(0xFFB0265A)
    Kind.CHECKLIST -> Color(0xFF0C6A86)
    Kind.DICE -> Color(0xFF33475B)
}

class MainActivity : ComponentActivity() {
    private val dateChanged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            (application as TinyTools).workshop.today = LocalDate.now()
        }
    }

    override fun onStart() {
        super.onStart()
        val shop = (application as TinyTools).workshop
        shop.today = LocalDate.now()
        registerReceiver(dateChanged, IntentFilter(Intent.ACTION_DATE_CHANGED).apply {
            addAction(Intent.ACTION_TIME_CHANGED)
            addAction(Intent.ACTION_TIMEZONE_CHANGED)
            addAction(Intent.ACTION_TIME_TICK)
        })
        shop.resumeTimers()
        shop.startModel()
    }

    override fun onStop() {
        unregisterReceiver(dateChanged)
        super.onStop()
        // An engine that has stopped answering cannot be closed any more: it ends with the app, and the next start is a fresh one.
        if (!isChangingConfigurations && (application as TinyTools).workshop.isLost()) exitProcess(0)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val shop = (application as TinyTools).workshop
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Ink, background = Paper, surface = White)) {
                TinyToolsScreen(shop) { dark, awake ->
                    WindowCompat.getInsetsController(window, window.decorView).apply {
                        isAppearanceLightStatusBars = dark
                        isAppearanceLightNavigationBars = dark
                    }
                    if (awake) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
            }
        }
    }
}

@Composable
internal fun TinyToolsScreen(shop: Workshop, window: (Boolean, Boolean) -> Unit = { _, _ -> }) {
    val making = shop.making
    val saved = shop.current
    val kind = saved?.kind ?: making?.kind
    val run = saved?.run
    val step = saved?.let { shop.timerStep(it.id) }
    val colour = when {
        step != null && step % 2 == 1 -> Color(0xFF0C7FA0)
        kind != null -> kind.colour
        else -> Paper
    }
    // A card opens in its colour at once; only a tool that is being made, and a timer's next step, fade into theirs.
    val background by key(saved == null && making == null) { animateColorAsState(colour, tween(250), label = "Tool colour") }
    val awake = shop.keepsScreenOn
    SideEffect { window(background.luminance() > .5f, awake) }
    BackHandler(saved != null || making != null) { shop.back() }
    Column(Modifier.fillMaxSize().background(background).windowInsetsPadding(WindowInsets.safeDrawing)) {
        if (saved == null && making == null) Home(shop)
        else ToolScreen(shop, saved, making, kind, colour, run)
    }
}

private val examples = listOf(
    "20 seconds of push-ups, 10 seconds rest, 8 rounds",
    "swear jar: $1 for each swear",
    "count my coffees, three a day",
    "split a $58 pizza dinner between 4 people",
)

@Composable
private fun ColumnScope.Home(shop: Workshop) {
    var info by remember { mutableStateOf(false) }
    var remove by remember { mutableStateOf<Saved?>(null) }
    val waking = shop.tools.any { it.run?.startedAt != null }
    val today = shop.today
    val columns = if (LocalDensity.current.fontScale > 1.3f) 1 else 2
    val now by produceState(System.currentTimeMillis(), waking, shop.tools) {
        while (true) {
            value = System.currentTimeMillis()
            val expiry = shop.tools.map { it.madeAt + 60_000 - value }.filter { it > 0 }.minOrNull()
            delay(if (waking) 150 else (expiry ?: 30_000).coerceIn(100, 30_000))
        }
    }
    val keyboard = WindowInsets.ime.getBottom(LocalDensity.current) > 0
    LazyColumn(Modifier.weight(1f).fillMaxWidth(), contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, bottom = 34.dp), verticalAlignment = Alignment.CenterVertically) {
                StepLine(1, "Type one sentence", Ink, Modifier.weight(1f))
                Box(Modifier.size(48.dp).clickable(role = Role.Button) { info = true }
                    .semantics { contentDescription = "About Tiny Tools" }, contentAlignment = Alignment.Center) {
                    Box(Modifier.size(24.dp).border(1.dp, Ink, CircleShape), contentAlignment = Alignment.Center) {
                        Text("i", fontSize = 14.sp, lineHeight = 16.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
            Ask(shop.homeWords, { shop.homeWords = it }, { shop.focus(null) }, { shop.send(shop.homeWords) })
            Spacer(Modifier.height(12.dp))
            ModelPanel(shop, Ink)
            shop.message?.let { Text(it, color = Ink) }
        }
        if (keyboard) return@LazyColumn
        if (shop.tools.isEmpty()) {
            item { Text("Try one of these", Modifier.padding(top = 6.dp), color = Ink, fontWeight = FontWeight.Bold) }
            items(examples) { example ->
                Text(example, Modifier.fillMaxWidth().background(White, RoundedCornerShape(16.dp))
                    .clickable(role = Role.Button) { shop.homeWords = example }.heightIn(min = 48.dp).padding(12.dp), color = Ink)
            }
            item {
                Text("It makes timers, counters, running totals, random picks, calculators, days until a date, checklists and dice.",
                    Modifier.padding(vertical = 4.dp), color = Color(0xFF6A6A62), fontSize = 14.sp)
            }
        } else {
            items(shop.tools.chunked(columns), key = { it.first().id }) { row ->
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    row.forEach { saved ->
                        CardTile(saved, saved.run, now, today, Modifier.weight(1f), { shop.open(saved.id) }, { remove = saved })
                    }
                    if (row.size < columns) Spacer(Modifier.weight(1f))
                }
            }
        }
    }
    if (info) AlertDialog(onDismissRequest = { info = false }, title = { Text("About Tiny Tools") }, text = {
        Text("Qwen3.5-4B by Qwen, licensed under Apache 2.0, in LiteRT-LM form from huggingface.co/litert-community/Qwen3.5-4B. " +
            "It runs on your phone’s GPU with LiteRT-LM. Tiny Tools does not send your words anywhere. Tiny Tools is a sample app and is not made by Qwen.")
    }, confirmButton = { TextButton(onClick = { info = false }) { Text("Close") } })
    remove?.let { saved ->
        AlertDialog(onDismissRequest = { remove = null }, title = { Text("Remove this tool?") },
            confirmButton = { TextButton(onClick = { shop.remove(saved.id); remove = null }) { Text("Remove") } },
            dismissButton = { TextButton(onClick = { remove = null }) { Text("Cancel") } })
    }
}

@Composable
private fun CardTile(saved: Saved, run: TimerRun?, now: Long, today: LocalDate, modifier: Modifier, open: () -> Unit, remove: () -> Unit) {
    val fresh = now - saved.madeAt in 0 until 60_000
    val colour = saved.kind.colour
    val scale = LocalDensity.current.fontScale.coerceAtLeast(1f)
    val height = (100 * scale).dp
    Column(modifier.heightIn(min = height)
        .clip(RoundedCornerShape(20.dp)).background(colour)
        .combinedClickable(role = Role.Button, onClick = open, onLongClickLabel = "Remove tool", onLongClick = remove)
        .padding(horizontal = 14.dp, vertical = 10.dp), verticalArrangement = Arrangement.SpaceBetween) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            val value = cardValue(saved, run, today)
            val size = if (fresh && value.length > 5) 20 else if (fresh) 27 else if (value.length > 8) 25 else 31
            Text(value, Modifier.weight(1f), color = White, fontSize = size.sp,
                lineHeight = 35.sp, fontWeight = FontWeight.ExtraBold)
            if (fresh) Text("New", Modifier.background(White, RoundedCornerShape(9.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
                color = colour, fontSize = 12.sp, lineHeight = 15.sp, fontWeight = FontWeight.Bold)
        }
        Text(saved.tool.title.orEmpty().ifBlank { saved.kind.word.replaceFirstChar { it.uppercase() } }, color = White,
            fontSize = 15.sp, lineHeight = 18.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
internal fun ModelPanel(shop: Workshop, ink: Color) {
    val state = shop.modelState
    if (state == ModelState.Ready) return
    val line = when (state) {
        is ModelState.Missing -> state.message ?: "Download the model once to make tools offline."
        is ModelState.Downloading -> if (state.bytes == ModelFile.SIZE) "Checking the model…"
            else "Downloading the model… ${state.bytes * 100 / ModelFile.SIZE}%"
        ModelState.Opening -> "Opening the model…"
        ModelState.Stopping -> "Stopping…"
        is ModelState.Failed -> state.message
        ModelState.Ready -> return
    }
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.Start) {
        Text(line, color = ink, fontSize = 15.sp)
        if (state is ModelState.Downloading) {
            LinearProgressIndicator(progress = { (state.bytes.toDouble() / ModelFile.SIZE).toFloat() },
                modifier = Modifier.fillMaxWidth().padding(top = 6.dp), color = ink, trackColor = ink.copy(alpha = .2f))
            Text("Keep the app open. If it stops, it goes on from there next time.", color = ink, fontSize = 15.sp)
            TextButton(onClick = shop::cancelDownload, contentPadding = PaddingValues(0.dp)) { Text("Cancel", color = ink) }
        } else if (state is ModelState.Missing || state is ModelState.Failed && state.retry) {
            Button(onClick = shop::getModel, modifier = Modifier.padding(top = 6.dp).heightIn(min = 48.dp),
                colors = ButtonDefaults.buttonColors(containerColor = ink, contentColor = if (ink == White) Ink else White)) {
                Text(if (state is ModelState.Failed) "Try again" else "Download model · 2.4 GB", fontSize = 16.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
internal fun Ask(value: String, edit: (String) -> Unit, focus: () -> Unit, submit: () -> Unit, change: Boolean = false) {
    val hint = if (change) "Change something?" else "What do you need?"
    val lines = if (change) 3 else 5
    val requester = remember { FocusRequester() }
    if (change) LaunchedEffect(Unit) { requester.requestFocus() }
    val keyboard = LocalSoftwareKeyboardController.current
    val manager = LocalFocusManager.current
    val send = {
        if (value.isNotBlank()) {
            keyboard?.hide()
            manager.clearFocus()
            submit()
        }
    }
    val shape = RoundedCornerShape(24.dp)
    val style = if (change) TextStyle(color = Ink, fontSize = 18.sp, lineHeight = 22.sp)
        else TextStyle(color = Ink, fontSize = 25.sp, lineHeight = 33.sp)
    Row(Modifier.fillMaxWidth().heightIn(min = if (change) 62.dp else 138.dp)
        .background(White, shape).border(if (change) 2.dp else 3.dp, Ink, shape)
        .padding(start = 19.dp, end = if (change) 7.dp else 14.dp, top = if (change) 7.dp else 17.dp, bottom = if (change) 7.dp else 14.dp),
        verticalAlignment = if (change) Alignment.CenterVertically else Alignment.Top,
        horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        NoLearning {
            BasicTextField(value, { text -> edit(text.take(200).split("\n", limit = lines + 1).take(lines).joinToString("\n")) },
                Modifier.weight(1f).heightIn(min = if (change) 48.dp else 107.dp).focusRequester(requester)
                    .onFocusChanged { if (it.isFocused) focus() }.semantics { contentDescription = hint },
                textStyle = style, cursorBrush = SolidColor(Ink), maxLines = lines,
                keyboardOptions = KeyboardOptions(autoCorrectEnabled = false, imeAction = ImeAction.Send, hintLocales = LocaleList("en-US")),
                keyboardActions = KeyboardActions(onSend = { send() }), decorationBox = { field ->
                    Box(Modifier.fillMaxWidth(), contentAlignment = if (change) Alignment.CenterStart else Alignment.TopStart) {
                        if (change && value.isEmpty()) Text(hint, color = Color(0xFF6F6E67), fontSize = 18.sp, lineHeight = 22.sp)
                        field()
                    }
                })
        }
        Box(Modifier.align(if (change) Alignment.CenterVertically else Alignment.Bottom)
            .size(if (change) 48.dp else 52.dp).clip(CircleShape).background(if (value.isBlank()) Ink.copy(alpha = .25f) else Ink)
            .clickable(enabled = value.isNotBlank(), role = Role.Button, onClick = send)
            .semantics { contentDescription = "Send" }, contentAlignment = Alignment.Center) {
            Canvas(Modifier.size(if (change) 25.dp else 36.dp)) {
                val x = size.width / 2
                val top = size.height * .17f
                val wing = size.width * .17f
                val stroke = 2.dp.toPx()
                drawLine(White, Offset(x, top), Offset(x, size.height * .83f), stroke, StrokeCap.Round)
                drawLine(White, Offset(x, top), Offset(x - wing, top + wing), stroke, StrokeCap.Round)
                drawLine(White, Offset(x, top), Offset(x + wing, top + wing), stroke, StrokeCap.Round)
            }
        }
    }
}

@Composable
internal fun NoLearning(number: Boolean = false, content: @Composable () -> Unit) {
    InterceptPlatformTextInput(interceptor = { request, next ->
        next.startInputMethod { info ->
            request.createInputConnection(info).also {
                info.inputType = info.inputType or if (number) InputType.TYPE_NUMBER_FLAG_SIGNED else InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                info.imeOptions = info.imeOptions or EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            }
        }
    }, content = content)
}

internal fun clock(seconds: Long) = "%d:%02d".format(Locale.US, seconds / 60, seconds % 60)
