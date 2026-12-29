@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package io.github.johnrocky.tinytools

import android.os.SystemClock
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.text.DecimalFormat
import java.text.DecimalFormatSymbols
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.math.abs
import kotlin.random.Random

@Composable
internal fun ColumnScope.ToolScreen(shop: Workshop, saved: Saved?, making: Making?, kind: Kind?, colour: Color, run: TimerRun?) {
    val tool = saved?.tool ?: making?.tool
    val ink = if (kind == null) Ink else White
    val keyboard = WindowInsets.ime.getBottom(LocalDensity.current) > 0
    val before = shop.highlight?.before
    val scroll = rememberScrollState()
    if (making != null) LaunchedEffect(Unit) { scroll.scrollTo(0) }
    // The last words may still be on their way down when the model has finished: the screen of step 3 stays until they are there.
    val words = making?.words ?: saved?.words.orEmpty()
    val flights = remember(words) { Flights(words) }
    // The eight kinds, then the picked one, each stay long enough to be seen. The model does not wait for that.
    var seen by remember(words) { mutableIntStateOf(0) }
    val known by rememberUpdatedState(making?.kind)
    if (making != null && making.id == null && making.since != 0L) LaunchedEffect(words) {
        delay(350)
        snapshotFlow { known }.first { it != null }
        seen = 1
        delay(650)
        seen = 2
    }
    val step = when {
        making != null && making.id == null -> if (making.tool == null || seen < 2) 2 else 3
        making == null && flights.open(tool) -> 3
        else -> 4
    }
    val filling = flights.takeIf { step == 3 }
    Box(Modifier.weight(1f).fillMaxWidth().clipToBounds().onGloballyPositioned { flights.screen = it }) {
        Column(Modifier.fillMaxSize().verticalScroll(scroll).padding(bottom = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            AnimatedVisibility(making != null || step == 3) { Sentence(words, tool.takeIf { step != 2 }, flights) }
            if (making != null || shop.readyLine != null) MakingHeader(making, shop.readyLine, step, ink)
            if (step == 2) {
                Kinds(making?.kind.takeIf { seen > 0 }, colour)
            } else {
                AnimatedVisibility(filling != null) { if (kind != null) KindTag(kind) }
                if (kind == null || kind == Kind.TIMER) {
                    TimerBody(shop, saved, tool as? Tool.Timer, run, making, before as? Tool.Timer, kind != null, keyboard, colour, filling)
                } else if (kind == Kind.TOTAL) {
                    TotalBody(shop, saved, tool as? Tool.Total, before as? Tool.Total, colour, filling)
                } else {
                    Title(tool?.title.orEmpty(), White, before != null && before.title != tool?.title, filling != null)
                    OtherBody(shop, saved, kind, tool, making, before, colour, filling)
                }
            }
        }
        FlyingWords(flights)
    }
    // While the model is opening, a finished tool works already: the line comes only when somebody waits for it.
    Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp)) {
        if (making != null || shop.modelState != ModelState.Opening) ModelPanel(shop, ink)
        shop.message?.let { Text(it, color = ink) }
    }
    if (saved != null && making == null) {
        var editing by remember { mutableStateOf(false) }
        if (editing) {
            var sawKeyboard by remember { mutableStateOf(false) }
            LaunchedEffect(keyboard) {
                if (keyboard) sawKeyboard = true else if (sawKeyboard) editing = false
            }
            BackHandler { editing = false }
            Box(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                Ask(shop.changeWords, { shop.changeWords = it }, { shop.focus(saved.kind) }, {
                    shop.send(shop.changeWords)
                    editing = false
                }, change = true)
            }
        } else Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            val tapped = saved.kind == Kind.TOTAL && saved.counts.values.any { it > 0 }
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                if (tapped) TextButton(onClick = { shop.edit(saved, shop.taps::undo) }, enabled = shop.taps.canUndo) {
                    Text("Undo", color = White.copy(alpha = if (shop.taps.canUndo) 1f else .5f), fontSize = 16.sp)
                }
            }
            TextButton(onClick = { editing = true }, modifier = Modifier.heightIn(min = 48.dp).semantics { contentDescription = "Change it" }) {
                Text("Change it", color = White, fontSize = 16.sp)
            }
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) { if (tapped) StartAgain(shop, saved) }
        }
    }
}

@Composable
private fun StartAgain(shop: Workshop, saved: Saved) {
    var confirm by remember { mutableStateOf(false) }
    TextButton(onClick = { confirm = true }) { Text("Start again", color = White, fontSize = 16.sp) }
    if (confirm) AlertDialog(onDismissRequest = { confirm = false }, title = { Text("Start again?") },
        text = { Text("All counts will go back to zero.") },
        confirmButton = { TextButton(onClick = {
            confirm = false
            shop.edit(saved, shop.taps::startAgain)
        }) { Text("Start again") } },
        dismissButton = { TextButton(onClick = { confirm = false }) { Text("Cancel") } })
}

@Composable
private fun Title(text: String, ink: Color, changed: Boolean, blank: Boolean) {
    Box(Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 16.dp).heightIn(min = 44.dp),
        contentAlignment = Alignment.Center) {
        if (blank && text.isEmpty()) Hole(180.dp, 32.dp, ink)
        else Text(text, mark(changed).padding(horizontal = 8.dp), color = ink, fontSize = 34.sp,
            lineHeight = 38.sp, fontWeight = FontWeight.ExtraBold, textAlign = TextAlign.Center)
    }
}

@Composable
private fun TimerBody(shop: Workshop, saved: Saved?, timer: Tool.Timer?, run: TimerRun?, making: Making?,
    before: Tool.Timer?, known: Boolean, keyboard: Boolean, colour: Color, flights: Flights?) {
    val first = timer?.steps?.firstOrNull()?.seconds?.takeIf { it > 0 }
    val running = run?.startedAt != null
    val frame = produceState(SystemClock.elapsedRealtime(), run) {
        value = SystemClock.elapsedRealtime()
        if (running) while (true) withFrameNanos { value = SystemClock.elapsedRealtime() }
    }
    val display by remember(timer, run, frame, saved != null) {
        derivedStateOf(structuralEqualityPolicy()) {
            if (saved == null) null else timer?.place(run?.elapsed(frame.value) ?: 0)?.let {
                Triple(it.round, it.step, it.seconds)
            }
        }
    }
    val step = if (run != null) display?.second else null
    val done = display?.third == 0L
    val title = if (running && step != null) timer?.steps?.getOrNull(step)?.say else timer?.title
    val fill by animateFloatAsState(if (first == null) 0f else 1f, tween(400), label = "Timer ring")
    val seconds = display?.third ?: first?.toLong()
    val size = if (keyboard) 170.dp else 270.dp
    Title(if (done) "Done" else title.orEmpty(), White, before != null && before.title != timer?.title, flights != null)
    Box(Modifier.padding(top = 8.dp).size(size), contentAlignment = Alignment.Center) {
        if (known) Canvas(Modifier.fillMaxSize()) {
            val stroke = this.size.minDimension * (20f / 270)
            val inset = this.size.minDimension * (17f / 270)
            val origin = Offset(inset, inset)
            val bounds = Size(this.size.width - 2 * inset, this.size.height - 2 * inset)
            val at = if (run != null) timer?.place(run.elapsed(frame.value)) else null
            val fraction = at?.let { if (it.lengthMs > 0) it.leftMs.toFloat() / it.lengthMs else 0f } ?: fill
            drawArc(White.copy(alpha = .25f), -90f, 360f, false, origin, bounds, style = Stroke(stroke))
            if (fraction > 0f) drawArc(White, -90f, 360 * fraction, false, origin, bounds, style = Stroke(stroke, cap = StrokeCap.Round))
        }
        if (seconds != null) {
            val value = if (seconds < 100) seconds.toString() else clock(seconds)
            val font = when {
                value.length > 7 -> if (keyboard) 16 else 25
                value.length >= 4 -> if (keyboard) 34 else 54
                else -> if (keyboard) 53 else 92
            }
            Text(value, color = White, fontSize = font.sp, lineHeight = (font + 4).sp, fontWeight = FontWeight.ExtraBold)
        } else if (flights != null) Hole(110.dp, 64.dp, White)
    }
    val rounds = timer?.rounds
    Box(Modifier.heightIn(min = 32.dp), contentAlignment = Alignment.Center) {
        if (rounds != null && rounds > 1 && (saved != null || making?.stepsReady == true)) Text("Round ${display?.first ?: 1} of $rounds",
            mark(before != null && before.rounds != rounds).padding(horizontal = 8.dp), color = White,
            fontSize = 20.sp, lineHeight = 24.sp, fontWeight = FontWeight.Bold)
    }
    Row(Modifier.heightIn(min = 46.dp).horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
        timer?.steps?.forEachIndexed { i, item ->
            val n = item.seconds
            if (n != null && n > 0) Part(flights, timer, i, { Hole(92.dp, 36.dp, White, it, next = false) }) {
                Chip("${item.say} ${clock(n.toLong())}", i == step || before != null && before.steps.getOrNull(i) != item, colour)
            }
        }
        if (flights != null) repeat(flights.blanks(Kind.TIMER, parts(timer).size)) { Hole(92.dp, 36.dp, White, next = it == 0) }
    }
    Row(Modifier.padding(top = 12.dp, start = 12.dp, end = 12.dp).heightIn(min = 54.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (making == null && saved != null) {
            val action = when {
                done -> "Again"
                running -> "Pause"
                (run?.spent ?: 0) > 0 -> "Go on"
                else -> "Start"
            }
            Action(action, colour) { shop.switchTimer(saved) }
            if (run != null && !done) TextButton(onClick = { shop.resetTimer(saved.id) }) { Text("Reset", color = White, fontSize = 16.sp) }
        }
    }
}

@Composable
private fun TotalBody(shop: Workshop, saved: Saved?, total: Tool.Total?, before: Tool.Total?, colour: Color, flights: Flights?) {
    val counts = saved?.counts.orEmpty()
    val sum = total?.sum(counts).orEmpty()
    val size = when {
        sum.length <= 3 -> 104
        sum.length <= 5 -> 76
        sum.length <= 8 -> 48
        else -> 32
    }
    Column(Modifier.fillMaxWidth().padding(horizontal = 18.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        if (flights != null && total?.title.isNullOrEmpty()) Box(Modifier.padding(top = 16.dp).height(36.dp), contentAlignment = Alignment.Center) {
            Hole(170.dp, 30.dp, White)
        } else Text(total?.title.orEmpty(), Modifier.padding(top = 16.dp).heightIn(min = 36.dp)
            .then(mark(before != null && before.title != total?.title)), color = White, fontSize = 29.sp,
            lineHeight = 36.sp, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center)
        Box(Modifier.heightIn(min = 110.dp), contentAlignment = Alignment.Center) {
            // Without its unit the sum would be "0" for a moment, and then "$0": until then it only holds its place.
            val early = flights != null && total?.unit.isNullOrEmpty() && total?.lines.isNullOrEmpty()
            Text(sum.ifEmpty { "0" }, color = if (early) Color.Transparent else if (flights != null || saved == null) White.copy(alpha = .35f) else White, fontSize = size.sp,
                lineHeight = (size + 6).sp, fontWeight = FontWeight.ExtraBold, textAlign = TextAlign.Center)
        }
        if (total != null && !total.money && total.unit.isNotEmpty()) Text(total.unit, color = White, fontSize = 19.sp)
        Spacer(Modifier.height(16.dp))
        total?.lines?.forEachIndexed { index, line ->
            val count = counts[line.name] ?: 0L
            val changed = before != null && (before.unit != total.unit || before.lines.getOrNull(index) != line)
            if (index > 0) Spacer(Modifier.height(10.dp))
            Part(flights, total, index, { BlankLine(it, next = false) }) {
                Row(Modifier.fillMaxWidth().background(if (changed) Yellow else White, RoundedCornerShape(18.dp))
                    .then(if (flights != null) Modifier.border(4.dp, Yellow, RoundedCornerShape(18.dp)) else Modifier)
                    .padding(start = 18.dp, end = 14.dp, top = 12.dp, bottom = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(line.name, Modifier.weight(1f), color = Ink, fontSize = 23.sp, lineHeight = 28.sp, fontWeight = FontWeight.Bold)
                    if (count > 0) Text("×$count", Modifier.widthIn(max = 70.dp), color = Ink.copy(alpha = .72f),
                        fontSize = 19.sp, lineHeight = 23.sp)
                    val button = total.button(line)
                    val action = if (button.startsWith("−")) "Subtract" else "Add"
                    val unit = if (total.money || total.unit.isEmpty()) "" else " ${total.unit}"
                    Button(onClick = { if (saved != null) shop.edit(saved) { shop.taps.add(it, line.name) } },
                        modifier = Modifier.widthIn(min = 86.dp, max = 140.dp).heightIn(min = 58.dp)
                            .semantics { contentDescription = "$action ${button.drop(1)}$unit, ${line.name}" },
                        enabled = saved != null, shape = RoundedCornerShape(15.dp), contentPadding = PaddingValues(8.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = colour, contentColor = White,
                            disabledContainerColor = colour, disabledContentColor = White)) {
                        Text(button, fontSize = 24.sp, lineHeight = 30.sp, fontWeight = FontWeight.ExtraBold)
                    }
                }
            }
        }
        if (flights != null) repeat(flights.blanks(Kind.TOTAL, total?.lines.orEmpty().size)) {
            if (it > 0 || !total?.lines.isNullOrEmpty()) Spacer(Modifier.height(10.dp))
            BlankLine(next = it == 0)
        }
    }
}

/** A line of a total with nothing in it yet: a name and an amount are missing. */
@Composable
private fun BlankLine(name: Modifier = Modifier, next: Boolean) {
    Row(Modifier.fillMaxWidth().background(White, RoundedCornerShape(18.dp)).padding(start = 18.dp, end = 14.dp, top = 12.dp, bottom = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
        Hole(150.dp, 34.dp, Color(0xFF7D8A84), name, next)
        Hole(86.dp, 58.dp, Color(0xFF7D8A84), next = next)
    }
}

/** An item of a list with nothing in it yet. */
@Composable
private fun BlankItem(name: Modifier = Modifier, next: Boolean) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 6.dp, vertical = 9.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Hole(30.dp, 30.dp, White, next = next)
        Hole(190.dp, 30.dp, White, name, next)
    }
}

@Composable
private fun OtherBody(shop: Workshop, saved: Saved?, kind: Kind, tool: Tool?, making: Making?, before: Tool?, colour: Color, flights: Flights?) {
    val scope = rememberCoroutineScope()
    var pick by remember(saved?.id) { mutableStateOf<String?>(null) }
    var roll by remember(saved?.id) { mutableStateOf<List<Int>?>(null) }
    // While the model writes, the last word of a list may still grow.
    fun written(index: Int, all: List<*>) = saved != null || index < all.lastIndex
    Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp)) {
        when (kind) {
            Kind.CHOOSER -> {
                val choices = (tool as? Tool.Chooser)?.choices.orEmpty()
                Hero(pick ?: saved?.pick ?: if (saved != null) "?" else "", before != null && before != tool)
                Box(Modifier.heightIn(min = 52.dp), contentAlignment = Alignment.Center) {
                    if (making == null && saved != null) Action("Pick", colour, pick == null) {
                        if (pick != null) return@Action
                        val chosen = choices.random()
                        if (shop.edit(saved) { it.copy(pick = chosen) }) {
                            pick = choices.first()
                            scope.launch {
                                val frames = maxOf(9, choices.size)
                                repeat(frames) { tick ->
                                    pick = choices[tick % choices.size]
                                    delay((tick + 1) * 900L / frames - tick * 900L / frames)
                                }
                                pick = null
                            }
                        }
                    }
                }
                Chips {
                    choices.forEachIndexed { index, choice ->
                        Part(flights, tool, index, { Hole(96.dp, 36.dp, White, it, next = false) }, written(index, choices)) {
                            Chip(choice, choice == (pick ?: saved?.pick) ||
                                before is Tool.Chooser && choice != before.choices.getOrNull(index), colour)
                        }
                    }
                    if (flights != null) repeat(flights.blanks(kind, choices.size)) { Hole(96.dp, 36.dp, White, next = it == 0) }
                }
            }
            Kind.DICE -> {
                val dice = tool as? Tool.Dice
                val values = roll ?: saved?.roll.orEmpty()
                val n = dice?.dice
                val sides = dice?.sides
                val changed = before != null && before != tool
                val shown = values.ifEmpty { if (n != null && n in 1..30 && sides == 6) List(n) { 0 } else emptyList() } // 0 = not rolled yet
                Box(Modifier.heightIn(min = 210.dp), contentAlignment = Alignment.Center) {
                    if (flights != null && (n == null || sides == null)) Hole(112.dp, 112.dp, White)
                    else if (shown.isEmpty()) Hero(if (n != null && sides != null) "${n}d$sides" else "", changed)
                    else Box(mark(changed && values.isEmpty())) { Chips { shown.forEach { Die(it, sides == 6, colour, if (shown.size <= 2) 112.dp else 64.dp) } } }
                }
                if (values.size > 1) Text("Total ${values.sum()}", color = White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                Box(Modifier.heightIn(min = 52.dp), contentAlignment = Alignment.Center) {
                    if (making == null && saved != null && n != null && sides != null) Action("Roll", colour, roll == null) {
                        if (roll != null) return@Action
                        val chosen = List(n) { Random.nextInt(1, sides + 1) }
                        if (shop.edit(saved) { it.copy(roll = chosen) }) {
                            roll = List(n) { Random.nextInt(1, sides + 1) }
                            scope.launch {
                                repeat(5) {
                                    delay(100)
                                    roll = List(n) { Random.nextInt(1, sides + 1) }
                                }
                                delay(100)
                                roll = null
                            }
                        }
                    }
                }
            }
            Kind.CALCULATOR -> {
                val calc = tool as? Tool.Calculator
                val unit = calc?.unit.orEmpty()
                Hero(if (calc != null && saved != null) result(calc, saved) else "", before != null && before != tool, 130.dp)
                if (unit.isNotBlank() && unit != saved?.sign) Text(unit, color = White, fontSize = 20.sp)
                calc?.inputs?.forEachIndexed { index, input ->
                    key(saved?.id, input.name) {
                        Part(flights, tool, index, { Hole(Dp.Unspecified, 56.dp, White, it.fillMaxWidth(), next = false) }) { NoLearning(number = true) {
                            OutlinedTextField(saved?.numbers?.get(input.name) ?: decimal(input.value, 15), { value ->
                                if (saved != null) shop.edit(saved) {
                                    it.copy(numbers = it.numbers + (input.name to value.take(40)),
                                        commas = if (commaDecimals()) it.commas + input.name else it.commas - input.name)
                                }
                            }, Modifier.fillMaxWidth().then(mark(before is Tool.Calculator && input != before.inputs.getOrNull(index))),
                                enabled = saved != null, label = { Text(input.name) }, singleLine = true,
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                                colors = OutlinedTextFieldDefaults.colors(focusedTextColor = White, unfocusedTextColor = White,
                                    disabledTextColor = White, focusedBorderColor = White, unfocusedBorderColor = White.copy(alpha = .7f),
                                    disabledBorderColor = White.copy(alpha = .7f), focusedLabelColor = White, unfocusedLabelColor = White,
                                    disabledLabelColor = White, cursorColor = White))
                        } }
                    }
                }
                if (flights != null) repeat(flights.blanks(kind, calc?.inputs.orEmpty().size)) { Hole(Dp.Unspecified, 56.dp, White, Modifier.fillMaxWidth(), it == 0) }
            }
            Kind.COUNTDOWN -> {
                val date = (tool as? Tool.Countdown)?.date
                val today = shop.today
                val days = date?.let { ChronoUnit.DAYS.between(today, it) }
                val changed = before is Tool.Countdown && before.date != date
                Hero(when {
                    days == null -> ""
                    days == 0L -> "Today"
                    days == -1L -> "1 day ago"
                    days < 0 -> "${-days} days ago"
                    else -> days.toString()
                }, changed, 150.dp)
                if (flights != null && date == null) Hole(200.dp, 40.dp, White)
                if (days != null && days > 0) Text(if (days == 1L) "day" else "days", color = White, fontSize = 22.sp)
                if (date != null) Text(date.format(DateTimeFormatter.ofPattern("MMMM d, uuuu", Locale.ENGLISH)),
                    mark(changed).padding(horizontal = 6.dp), color = White, fontSize = 19.sp)
            }
            Kind.CHECKLIST -> {
                val items = (tool as? Tool.Checklist)?.items.orEmpty()
                if (items.isNotEmpty() && flights == null) Text("${items.count { it in saved?.ticks.orEmpty() }} of ${items.size}",
                    mark(before is Tool.Checklist && before.items != items), color = White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                items.forEachIndexed { index, name ->
                    val checked = name in saved?.ticks.orEmpty()
                    Part(flights, tool, index, { BlankItem(it, next = false) }, written(index, items)) {
                        Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).then(mark(before is Tool.Checklist && name != before.items.getOrNull(index)))
                            .toggleable(value = checked, enabled = saved != null, role = Role.Checkbox) {
                                if (saved != null) shop.edit(saved) { current ->
                                    current.copy(ticks = if (name in current.ticks) current.ticks - name else current.ticks + name)
                                }
                            }.padding(horizontal = 6.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            Box(Modifier.size(30.dp).background(if (checked) White else White.copy(alpha = .22f), CircleShape),
                                contentAlignment = Alignment.Center) { if (checked) Text("✓", color = colour, fontWeight = FontWeight.Bold) }
                            Text(name, color = White, fontSize = 19.sp, lineHeight = 23.sp)
                        }
                    }
                }
                if (flights != null) repeat(flights.blanks(kind, items.size)) { BlankItem(next = it == 0) }
            }
            Kind.COUNTER -> {
                val lines = (tool as? Tool.Counter)?.counters.orEmpty()
                val one = lines.singleOrNull()
                val counts = saved?.countsOn(shop.today).orEmpty()
                val canReset = counts.values.any { it != 0L }
                if (saved != null && one != null && flights == null) {
                    val count = counts[one.name] ?: 0L
                    Hero(if (one.goal > 0) "$count / ${one.goal}" else "$count", before != null && before != tool, 170.dp)
                    if (one.goal > 0) LinearProgressIndicator(progress = { (count.toDouble() / one.goal).toFloat().coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp).height(8.dp), color = White, trackColor = White.copy(alpha = .25f), drawStopIndicator = {})
                    Row(Modifier.padding(top = 18.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Action("+ 1", colour, says = "Add to ${one.name}", modifier = Modifier.weight(1f, fill = false)) { shop.count(saved, one.name, 1) }
                        TextButton(onClick = { shop.count(saved, one.name, -1) }, modifier = Modifier.semantics { contentDescription = "Subtract from ${one.name}" }) {
                            Text("− 1", color = White, fontSize = 18.sp)
                        }
                        if (canReset) ResetCounts(shop, saved)
                    }
                }
                if (saved == null || one == null || flights != null) lines.forEachIndexed { index, line ->
                    val count = counts[line.name] ?: 0L
                    Part(flights, tool, index, { Hole(Dp.Unspecified, 56.dp, White, it.fillMaxWidth(), next = false) }, written(index, lines)) { Column(Modifier.fillMaxWidth().background(White.copy(alpha = .15f), RoundedCornerShape(18.dp))
                        .then(mark(before is Tool.Counter && line != before.counters.getOrNull(index))).padding(horizontal = 12.dp, vertical = 4.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(line.name, Modifier.weight(1f), color = White, fontSize = 19.sp, lineHeight = 23.sp)
                            if (saved != null) {
                                TextButton(onClick = { shop.count(saved, line.name, -1) },
                                    modifier = Modifier.widthIn(min = 48.dp).semantics { contentDescription = "Subtract from ${line.name}" },
                                    contentPadding = PaddingValues(0.dp)) { Text("−", color = White, fontSize = 25.sp) }
                                Text(count.toString(), color = White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                                TextButton(onClick = { shop.count(saved, line.name, 1) },
                                    modifier = Modifier.widthIn(min = 48.dp).semantics { contentDescription = "Add to ${line.name}" },
                                    contentPadding = PaddingValues(0.dp)) { Text("+", color = White, fontSize = 25.sp) }
                            }
                        }
                        if (line.goal > 0) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            LinearProgressIndicator(progress = { (count.toDouble() / line.goal).toFloat().coerceIn(0f, 1f) },
                                modifier = Modifier.weight(1f).height(3.dp), color = White, trackColor = White.copy(alpha = .25f))
                            Text("$count / ${line.goal}", color = White, fontSize = 15.sp)
                        }
                    } }
                }
                if (flights != null) repeat(flights.blanks(kind, lines.size)) { Hole(Dp.Unspecified, 56.dp, White, Modifier.fillMaxWidth(), it == 0) }
                if (saved != null && one == null && canReset) ResetCounts(shop, saved)
            }
            Kind.TIMER, Kind.TOTAL -> Unit
        }
    }
}

@Composable
private fun ResetCounts(shop: Workshop, saved: Saved) {
    TextButton(onClick = { shop.resetCounts(saved) }) { Text("Reset", color = White, fontSize = 16.sp) }
}

@Composable
private fun Action(text: String, colour: Color, enabled: Boolean = true, says: String = text, modifier: Modifier = Modifier, action: () -> Unit) {
    Button(onClick = action, enabled = enabled, modifier = modifier.widthIn(min = 174.dp).heightIn(min = 52.dp)
        .then(if (says == text) Modifier else Modifier.semantics { contentDescription = says }),
        colors = ButtonDefaults.buttonColors(containerColor = White, contentColor = colour,
            disabledContainerColor = White.copy(alpha = .65f), disabledContentColor = colour)) {
        Text(text, fontSize = 22.sp, lineHeight = 26.sp, fontWeight = FontWeight.ExtraBold)
    }
}

@Composable
private fun Hero(text: String, changed: Boolean, height: Dp = 210.dp) {
    val keyboard = WindowInsets.ime.getBottom(LocalDensity.current) > 0
    val size = when {
        text.length > 18 -> 32
        text.length > 9 -> 44
        keyboard || text.length > 7 -> 62
        text.length > 4 -> 78
        else -> 112
    }
    Box(Modifier.fillMaxWidth().heightIn(min = if (keyboard) 80.dp else height), contentAlignment = Alignment.Center) {
        Text(text, mark(changed).padding(horizontal = 6.dp), color = White, fontSize = size.sp,
            lineHeight = (size + 6).sp, textAlign = TextAlign.Center, fontWeight = FontWeight.ExtraBold)
    }
}

private fun mark(changed: Boolean) = if (changed) Modifier.background(White.copy(alpha = .26f), RoundedCornerShape(12.dp)) else Modifier

@Composable
private fun Chips(content: @Composable FlowRowScope.() -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
        verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
}

@Composable
private fun Chip(text: String, selected: Boolean, colour: Color) {
    Text(text, Modifier.background(if (selected) White else White.copy(alpha = .24f), RoundedCornerShape(14.dp))
        .padding(horizontal = 14.dp, vertical = 8.dp), color = if (selected) colour else White,
        fontSize = 17.sp, lineHeight = 20.sp, fontWeight = FontWeight.Bold)
}

@Composable
private fun Die(value: Int, dots: Boolean, colour: Color, side: Dp) {
    Box(Modifier.size(side).background(White, RoundedCornerShape(side / 5))
        .semantics { contentDescription = if (value == 0) "Die, not rolled yet" else "Die showing $value" }, contentAlignment = Alignment.Center) {
        if (!dots) Text(value.toString(), color = colour, fontSize = (side.value * .4f).sp, fontWeight = FontWeight.Bold)
        else Canvas(Modifier.fillMaxSize()) {
            fun dot(x: Float, y: Float) = drawCircle(colour, size.width / 14, Offset(size.width * x, size.height * y))
            if (value % 2 == 1) dot(.5f, .5f)
            if (value >= 2) { dot(.26f, .26f); dot(.74f, .74f) }
            if (value >= 4) { dot(.26f, .74f); dot(.74f, .26f) }
            if (value == 6) { dot(.26f, .5f); dot(.74f, .5f) }
        }
    }
}

private fun decimal(value: Double, places: Int, fixed: Boolean = false) =
    DecimalFormat("0." + (if (fixed) "0" else "#").repeat(places), DecimalFormatSymbols(Locale.US)).format(value)

private fun result(tool: Tool.Calculator, saved: Saved?): String {
    val inputs = tool.inputs.associate { input ->
        val value = saved?.numbers?.get(input.name)
        input.name to if (value == null) input.value else typedNumber(value, input.name in saved.commas) ?: Double.NaN
    }
    val value = runCatching { Formula.value(tool.formula.orEmpty(), inputs) }.getOrNull()
    if (value == null || !value.isFinite()) return "—"
    val sign = signOfResult(saved?.sign, tool.unit)
    if (sign == null) return decimal(value, 3)
    return (if (value < 0) "-" else "") + sign + decimal(abs(value), 2, fixed = true)
}

internal fun cardValue(saved: Saved, run: TimerRun?, today: LocalDate = LocalDate.now()): String = when (val tool = saved.tool) {
    is Tool.Timer -> tool.place(run?.elapsed(SystemClock.elapsedRealtime()) ?: 0).let {
        clock(if (run == null || run == TimerRun(boot = run.boot) || it.done) tool.wholeMs / 1000 else it.seconds)
    }
    is Tool.Counter -> tool.counters.first().let {
        val count = saved.countsOn(today)[it.name] ?: 0L
        if (it.goal == 0) count.toString() else "$count / ${it.goal}"
    }
    is Tool.Total -> tool.sum(saved.counts)
    is Tool.Chooser -> saved.pick ?: "?"
    is Tool.Calculator -> result(tool, saved)
    is Tool.Countdown -> ChronoUnit.DAYS.between(today, tool.date).toString()
    is Tool.Checklist -> "${tool.items.count { it in saved.ticks }} / ${tool.items.size}"
    is Tool.Dice -> if (saved.roll.isNotEmpty()) saved.roll.sum().toString() else if (tool.sides == 6) "?" else "${tool.dice}d${tool.sides}"
}
