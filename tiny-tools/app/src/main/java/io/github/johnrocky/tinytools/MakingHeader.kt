package io.github.johnrocky.tinytools

import android.os.SystemClock
import android.util.Log
import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.lerp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.layout
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.round
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

private val big = TextStyle(fontSize = 25.sp, lineHeight = 31.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.sp)

/** The way from a sentence to a tool has four steps, and each screen says which one it is. */
@Composable
internal fun StepLine(number: Int, words: String, ink: Color, modifier: Modifier = Modifier) {
    val side = with(LocalDensity.current) { 40.sp.toDp() }
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Box(Modifier.size(side).background(Yellow, CircleShape), contentAlignment = Alignment.Center) {
            Text("$number", color = Ink, style = big.copy(fontSize = 24.sp, fontWeight = FontWeight.ExtraBold))
        }
        Text(words, color = ink, style = big)
    }
}

/** Step 2 and 3 while the model works on a new tool, step 4 when it is there. A change has no steps. */
@Composable
internal fun MakingHeader(making: Making?, ready: ReadyLine?, step: Int, ink: Color) {
    Box(Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 4.dp)) {
        when {
            making == null && step == 4 ->
                if (ready == ReadyLine.CHANGED) Text("Ready. Changed on this phone.", color = ink, style = big) else StepLine(4, "Use it", ink)
            making?.since == 0L -> Text("Waiting for the model…", color = ink, style = big)
            making?.id != null -> {
                val dots by produceState(1) {
                    while (true) {
                        delay(300)
                        value = (value + 1) % 4
                    }
                }
                Text(buildAnnotatedString {
                    append("The AI in this phone is changing it" + ".".repeat(dots))
                    withStyle(SpanStyle(color = Color.Transparent)) { append(".".repeat(3 - dots)) }
                }, color = ink, style = big)
            }
            step == 2 -> StepLine(2, "The AI in this phone picks 1 of 8 tools", ink)
            else -> StepLine(3, "It fills in the blanks", ink)
        }
    }
}

private val Kind.label get() = when (this) {
    Kind.TIMER -> "Timer"
    Kind.COUNTER -> "Counter"
    Kind.TOTAL -> "Total"
    Kind.CHOOSER -> "Pick"
    Kind.CALCULATOR -> "Calculator"
    Kind.COUNTDOWN -> "Days"
    Kind.CHECKLIST -> "List"
    Kind.DICE -> "Dice"
}

/** Lines and dots on a field of 40 by 40. */
private val Kind.drawing get() = when (this) {
    Kind.TIMER -> "M20 8a14 14 0 1 0 .01 0z M20 22V13 M16 4h8 M20 4v4" to ""
    Kind.COUNTER -> "M15 6.500c1.500-3 10-3.500 10 1.500c0 3-2.500 4-5.500 4c3.500 0 6.500 1 6.500 4.500c0 5-9.500 6-12 2 M5 32h9 M26 32h9 M30.500 27.500v9" to ""
    Kind.TOTAL -> "M20 14c-1.500-4-11.500-4.500-11.500 1c0 6 12 3.500 12 9.500c0 6-11 5.500-12.500 .5 M14.500 6.500v27 M31.500 13.500v13 M25 20h13" to ""
    Kind.CHOOSER -> "M20 9a14 14 0 1 0 .01 0z M20 23V9 M20 23l12 7 M20 23L8 30 M16.500 2.500h7l-3.500 5z" to ""
    Kind.CALCULATOR -> "M11 3h18a4 4 0 0 1 4 4v26a4 4 0 0 1-4 4H11a4 4 0 0 1-4-4V7a4 4 0 0 1 4-4z M13 10.500h14" to
        "M13.500 19h.1 M20 19h.1 M26.500 19h.1 M13.500 25h.1 M20 25h.1 M26.500 25h.1 M13.500 31h.1 M20 31h.1 M26.500 31h.1"
    Kind.COUNTDOWN -> "M9 7h22a4 4 0 0 1 4 4v21a4 4 0 0 1-4 4H9a4 4 0 0 1-4-4V11a4 4 0 0 1 4-4z M5 15.500h30 M13 3v7 M27 3v7" to
        "M13 22.500h.1 M20 22.500h.1 M27 22.500h.1 M13 29.500h.1 M20 29.500h.1"
    Kind.CHECKLIST -> "M5 6h9v9H5z M5 25h9v9H5z M7 10.500l2.500 2.500l5.500-7.500 M20 11h15 M20 29.500h15" to ""
    Kind.DICE -> "M12 5h16a7 7 0 0 1 7 7v16a7 7 0 0 1-7 7H12a7 7 0 0 1-7-7V12a7 7 0 0 1 7-7z" to "M13 13h.1 M27 13h.1 M20 20h.1 M13 27h.1 M27 27h.1"
}

@Composable
private fun KindIcon(kind: Kind, colour: Color, side: Dp) {
    val (lines, dots) = remember(kind) { kind.drawing.toList().map { PathParser().parsePathString(it).toPath() } }
    Canvas(Modifier.size(side)) {
        scale(size.width / 40, Offset.Zero) {
            drawPath(lines, colour, style = Stroke(2.8f, cap = StrokeCap.Round, join = StrokeJoin.Round))
            drawPath(dots, colour, style = Stroke(4.5f, cap = StrokeCap.Round))
        }
    }
}

/**
 * Something waits here for the model: it breathes, so that nobody takes it for a picture that stands still. It does so in a few steps, because
 * the GPU that draws each new picture is the one the model works on.
 */
@Composable
private fun breath(from: Float, to: Float): State<Float> {
    val smooth = rememberInfiniteTransition(label = "Breath").animateFloat(from, to, infiniteRepeatable(tween(500), RepeatMode.Reverse), label = "Breath")
    return remember(smooth) { derivedStateOf { (smooth.value * 10).roundToInt() / 10f } }
}

/** What the model does first: it picks one of the eight kinds the app has. They are not buttons, nobody has to tap here. */
@Composable
internal fun Kinds(picked: Kind?, colour: Color) {
    val columns = if (LocalDensity.current.fontScale > 1.3f) 2 else 4
    val waiting by breath(.6f, 1f)
    Column(Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 22.dp).clearAndSetSemantics {
        contentDescription = "Timer, Counter, Total, Pick, Calculator, Days, List, Dice." + picked?.let { " Picked: ${it.label}." }.orEmpty()
    }, verticalArrangement = Arrangement.spacedBy(18.dp)) {
        for (row in Kind.entries.chunked(columns)) Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            for (kind in row) {
                val on = kind == picked
                val size by animateFloatAsState(if (on) 1.14f else 1f, tween(200), label = "Kind")
                val rest by animateFloatAsState(if (on || picked == null) 1f else .42f, tween(200), label = "Kind")
                val shape = RoundedCornerShape(16.dp)
                Column(Modifier.weight(1f).zIndex(if (on) 1f else 0f)
                    .graphicsLayer { scaleX = size; scaleY = size; alpha = if (picked == null) waiting else rest }
                    .then(if (on) Modifier.border(5.dp, Yellow, shape) else Modifier).padding(if (on) 4.dp else 0.dp)
                    .background(White, shape).heightIn(min = if (on) 100.dp else 108.dp).padding(vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterVertically)) {
                    KindIcon(kind, if (picked == null) Ink else colour, 46.dp)
                    Text(kind.label, color = if (picked == null) Ink else colour, fontSize = 14.sp, lineHeight = 17.sp, letterSpacing = 0.sp,
                        fontWeight = FontWeight.Bold, softWrap = false)
                }
            }
        }
    }
}

/** The picked kind, in the yellow it was picked in, over the blanks of its tool. */
@Composable
internal fun KindTag(kind: Kind) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, top = 12.dp)) {
        Row(Modifier.background(Yellow, RoundedCornerShape(12.dp)).padding(start = 9.dp, end = 13.dp, top = 5.dp, bottom = 5.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(7.dp)) {
            KindIcon(kind, Ink, 24.dp)
            Text(kind.label, color = Ink, fontSize = 19.sp, lineHeight = 24.sp, fontWeight = FontWeight.ExtraBold)
        }
    }
}

/** A blank: a place of the tool that the model has not filled in yet. */
@Composable
internal fun Hole(width: Dp, height: Dp, colour: Color, modifier: Modifier = Modifier, next: Boolean = true) {
    val strong by breath(.45f, 1f)
    Box(modifier.size(width, height).drawBehind {
        val line = 2.5.dp.toPx()
        drawRoundRect(colour.copy(alpha = if (next) strong else .45f), Offset(line / 2, line / 2), Size(size.width - line, size.height - line),
            CornerRadius(10.dp.toPx()), Stroke(line, pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 5.dp.toPx()))))
    })
}

private val between = Regex("""[,;\n]| and | or """)
private val number = Regex("""\d+(?:[.,]\d+)*""")
private val time = Regex("""\d+(?:\.\d+)?[\s-]*[hms][a-z]*(?:\s+(?:and\s+)?\d+[\s-]*[ms][a-z]*)?""", RegexOption.IGNORE_CASE)
private val goal = Regex("""\d|\b(?:an?|per|every|each) (?:hour|day|week|month)\b|\bdaily\b""", RegexOption.IGNORE_CASE)

/** The parts of [tool] that stand in the sentence as words, in the order the model writes them. Each one is a tool with that part alone. */
internal fun parts(tool: Tool?): List<Tool> = when (tool) {
    is Tool.Timer -> tool.steps.filter { (it.seconds ?: 0) > 0 }.map { tool.copy(steps = listOf(it)) }
    is Tool.Counter -> tool.counters.map { tool.copy(counters = listOf(it)) }
    is Tool.Total -> tool.lines.map { tool.copy(lines = listOf(it)) }
    is Tool.Chooser -> tool.choices.map { tool.copy(choices = listOf(it)) }
    is Tool.Calculator -> tool.inputs.map { tool.copy(inputs = listOf(it)) }
    is Tool.Checklist -> tool.items.map { tool.copy(items = listOf(it)) }
    is Tool.Countdown, is Tool.Dice, null -> emptyList()
}

/** Words of the sentence on their way down into the blanks. A part starts when the model has written it, so they go in the model's order. */
internal class Flights(val sentence: String) {
    class Flight(val part: Int, val words: String, val from: Offset, val to: Offset, val wait: Long)

    var screen: LayoutCoordinates? = null
    var bubble: LayoutCoordinates? = null
    var layout: TextLayoutResult? = null
    private val started = mutableSetOf<Int>()
    private var free = 0L
    val flying = mutableStateListOf<Flight>()
    val landed = mutableStateListOf<Int>()

    /** The blanks before the model has written them: a guess from the sentence. The finished tool has the parts that the model wrote. */
    fun blanks(kind: Kind, there: Int): Int {
        val list = sentence.substringAfter(':').split(between).filter(String::isNotBlank)
        val guess = when (kind) {
            Kind.TIMER -> time.findAll(sentence).count()
            Kind.TOTAL, Kind.CALCULATOR -> number.findAll(sentence).count()
            Kind.COUNTER -> list.count { !goal.containsMatchIn(it) }
            else -> if (list.size > 2 && list[0].trim().split(' ').size > 4) list.size - 1 else list.size // the first piece may only lead in
        }
        return (guess.coerceIn(1, 5) - there).coerceAtLeast(0)
    }

    /** The model can be finished while the last words are still on their way, or have not even left. */
    fun open(tool: Tool?) = flying.isNotEmpty() || started.isNotEmpty() && parts(tool).indices.any { it !in landed }

    /** Words that the sentence does not hold as the model wrote them do not fly: their blank is filled at once. */
    fun start(part: Int, tool: Tool?, place: LayoutCoordinates) {
        if (!started.add(part)) return
        Log.i("TinyTools", "part ${part + 1} is written")
        val screen = screen?.takeIf { it.isAttached }
        val bubble = bubble?.takeIf { it.isAttached }
        val text = layout?.takeIf { it.layoutInput.text.text == sentence }
        val range = parts(tool).getOrNull(part)?.let { marks(sentence, it).firstOrNull() }
        if (range == null || screen == null || bubble == null || text == null || !place.isAttached) {
            landed.add(part)
            return
        }
        // Parts that were written at the same time leave one after the other.
        val now = SystemClock.uptimeMillis()
        val leaves = maxOf(now, free)
        free = leaves + 140
        flying.add(Flight(part, sentence.substring(range), screen.localPositionOf(bubble, text.getBoundingBox(range.first).topLeft),
            screen.localPositionOf(place, Offset.Zero), leaves - now))
    }

}

/** A part of the tool, or its blank until the words are there. [written] is false while the model is still writing it. */
@Composable
internal fun Part(flights: Flights?, tool: Tool?, part: Int, blank: @Composable (Modifier) -> Unit, written: Boolean = true, there: @Composable () -> Unit) {
    if (flights == null || part in flights.landed) there()
    else blank(if (written) Modifier.onGloballyPositioned { flights.start(part, tool, it) } else Modifier)
}

@Composable
internal fun FlyingWords(flights: Flights) {
    for (flight in flights.flying) key(flight) {
        val way = remember { Animatable(0f) }
        var off by remember { mutableStateOf(false) }
        LaunchedEffect(Unit) {
            delay(flight.wait)
            off = true
            way.animateTo(1f, tween(450, easing = FastOutSlowInEasing))
            flights.landed.add(flight.part)
            delay(250) // the filled place is seen before the next screen comes
            flights.flying.remove(flight)
        }
        if (off && flight.part !in flights.landed) Text(flight.words, Modifier.layout { words, room ->
            val placeable = words.measure(room.copy(minWidth = 0, minHeight = 0))
            layout(placeable.width, placeable.height) {
                val at = lerp(flight.from, flight.to, way.value).round()
                placeable.place(at.x.coerceIn(0, maxOf(0, room.maxWidth - placeable.width)), at.y)
            }
        }.clearAndSetSemantics {}
            .background(Yellow, RoundedCornerShape(6.dp)).padding(horizontal = 5.dp, vertical = 2.dp),
            color = Ink, fontSize = 21.sp, lineHeight = 26.sp, letterSpacing = 0.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
internal fun Sentence(words: String, tool: Tool?, flights: Flights) {
    val ranges = remember(words, tool) { marks(words, tool) }
    var layout by remember(words) { mutableStateOf<TextLayoutResult?>(null) }
    Text(words, Modifier.fillMaxWidth().padding(start = 46.dp, end = 16.dp, top = 12.dp)
        .background(White, RoundedCornerShape(20.dp, 20.dp, 5.dp, 20.dp))
        .padding(horizontal = 15.dp, vertical = 11.dp).onGloballyPositioned { flights.bubble = it }.drawBehind {
            val text = layout ?: return@drawBehind
            val pad = 2.dp.toPx()
            for (range in ranges) {
                for (line in text.getLineForOffset(range.first)..text.getLineForOffset(range.last)) {
                    val start = maxOf(range.first, text.getLineStart(line))
                    val end = minOf(range.last + 1, text.getLineEnd(line, visibleEnd = true))
                    if (start >= end) continue
                    val first = text.getBoundingBox(start)
                    val last = text.getBoundingBox(end - 1)
                    val left = minOf(first.left, last.left) - pad
                    val right = maxOf(first.right, last.right) + pad
                    drawRoundRect(Yellow, Offset(left, first.top), Size(right - left, first.height), CornerRadius(4.dp.toPx()))
                }
            }
        }, color = Ink, fontSize = 19.sp, lineHeight = 25.sp, letterSpacing = 0.sp, onTextLayout = {
            layout = it
            flights.layout = it
        })
}
