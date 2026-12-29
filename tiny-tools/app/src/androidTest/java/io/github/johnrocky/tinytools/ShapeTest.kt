package io.github.johnrocky.tinytools

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.runner.RunWith
import java.time.LocalDate

/** The checks that need the phone's own regular expressions and JSON classes. None needs the model. */
@RunWith(AndroidJUnit4::class)
class ShapeTest {
    @Test
    fun shapes() = shape(InstrumentationRegistry.getInstrumentation().targetContext.assets.open("forms.json").bufferedReader().use { it.readText() })

    /** What only a phone shows: its regular expressions know the digits of every script, and its JSON writer escapes a slash. */
    @Test
    fun digitsAndSlashes() {
        for (digit in listOf("３", "٣")) {
            val sentence = "count $digit coffees a day"
            val found = marks(sentence, Tool.Counter(null, listOf(Count("Coffee", 3)))).map(sentence::substring)
            check(found == listOf("$digit coffees")) { found }
        }
        val json = """{"title":"Split the bill","inputs":[{"name":"cost","value":60},{"name":"people","value":3}],"formula":"cost / people","unit":""}"""
        val saved = Saved("one", "split a bill between 3 people", Kind.CALCULATOR, json, 1L)
        check(saved.jsonForChange() == json)
        val typed = saved.copy(numbers = mapOf("people" to "4")).jsonForChange()
        check(typed == json.replace(":3}", ":4}")) { typed }
    }
}

private fun shape(text: String) {
    val forms = Forms(text)
    val day = LocalDate.of(2026, 12, 26)
    var right = 0
    var wrong = 0
    fun expect(shape: Shape, text: String, wanted: Int) {
        val got = shape.read(text)
        check(got == wanted) { "Expected $wanted, got $got for <$text>" }
    }
    fun good(shape: Shape, text: String) {
        for (i in text.indices) expect(shape, text.take(i), 0)
        expect(shape, text, text.length)
        expect(shape, "$text more text", text.length)
        expect(shape, "$text\n```", text.length)
        right++
    }
    fun bad(shape: Shape, before: String, tail: String, complete: Boolean = false) {
        for (i in 0..before.length) expect(shape, before.take(i), if (complete && i == before.length) i else 0)
        for (i in 1..tail.length) expect(shape, before + tail.take(i), -1)
        wrong++
    }
    val pick = forms.pick.checker
    for ((_, answer) in forms.pick.examples) good(pick, answer)
    for (word in forms.pick.shape.removeSurrounding("(", ")").split('|')) good(pick, word)
    good(Shape("timer|none"), "  none")
    for (kind in Kind.entries) {
        val form = forms.of(kind, day)
        for ((_, answer) in form.examples) good(form.checker, answer)
    }

    val dice = forms.of(Kind.DICE, day).checker
    val timer = forms.of(Kind.TIMER, day).checker
    val date = forms.of(Kind.COUNTDOWN, day).checker
    val calc = forms.of(Kind.CALCULATOR, day).checker
    val title = """{"title":"X""" + "\""
    val count = """$title,"dice":"""
    val steps = """$title,"rounds":1,"steps":["""
    val step = """{"say":"Go","minutes":0,"seconds":5}"""
    val full = steps + List(12) { step }.joinToString(",")
    val value = """$title,"inputs":[{"name":"x","value":"""
    val dayStart = """$title,"date":""" + "\""
    good(timer, "$full]}")
    good(calc, value + """-0.5E+03}],"formula":"x","unit":""}""")
    good(dice, " \t{ \"title\" : \"abc\" , \n \"dice\": 1, \"sides\": 6 }")
    good(dice, """{"tit\u006ce":"\\\/\"\b\f\n\r\t\u0041","dice":2,"sides":6}""")
    expect(dice, count + "2,\"sides\":6}garbage", (count + "2,\"sides\":6}").length)

    bad(pick, "", "Timer")
    bad(pick, "timer", "s", complete = true)
    bad(pick, "tim", " ")
    bad(pick, "count", "x")
    bad(pick, " ", "```")
    bad(dice, "", "```json")
    bad(dice, " ", "[")
    bad(dice, "{", "}")
    bad(dice, "{", "'title'")
    bad(dice, "{\"", "dice\"")
    bad(dice, "{\"tit", "\"")
    bad(dice, "{\"title\"", "=")
    bad(dice, "{\"title\":", "null")
    bad(dice, "{\"title\":\"a", "\nb\"")
    bad(dice, "{\"title\":\"a", "\u0000")
    bad(dice, "{\"title\":\"\\", "x20")
    bad(dice, "{\"title\":\"\\u01", "z0")
    bad(dice, title, "}")
    bad(dice, "$title,\"", "sides\"")
    bad(dice, count, "\"2\"")
    bad(dice, count, "-1")
    bad(dice, count, "+1")
    bad(dice, count + "0", "1")
    bad(dice, count + "1", ".0")
    bad(dice, count + "1", "e2")
    bad(dice, count + "1", "}")
    bad(dice, count + "1,\"sides\":6", ",\"extra\":1}")
    bad(timer, steps, "]")
    bad(timer, steps, "true")
    bad(timer, steps + step + ",", "]")
    bad(timer, full, ",$step]}")
    bad(date, dayStart, "1999-01-01\"")
    bad(date, dayStart + "2026", "/12/01\"")
    bad(date, dayStart + "2026-", "21-01\"")
    bad(date, dayStart + "2026-01-0", "\"")
    bad(date, dayStart + "2026-01-01", "2\"")
    bad(calc, value, ".1")
    bad(calc, value + "-", " ")
    bad(calc, value + "-0", "2")
    bad(calc, value + "0.", "}")
    bad(calc, value + "1e+", "x")
    bad(calc, value + "1e2", "e3")

    for (schema in listOf("""{"type":"boolean"}""", """{"type":"array","items":{"type":"string","maxLength":2}}""",
        """{"type":"object","properties":{"x":{"type":"null"}}}""", """{"type":"object","additionalProperties":true}""")) {
        check(runCatching { Shape(schema) }.isFailure) { "Accepted $schema" }
    }
    println("SHAPES $right right, $wrong wrong")
}
