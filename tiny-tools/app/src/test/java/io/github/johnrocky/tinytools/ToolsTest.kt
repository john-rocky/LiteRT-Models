package io.github.johnrocky.tinytools

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.time.LocalDate
import java.util.Locale

class ToolsTest {
    @get:Rule val folder = TemporaryFolder()
    private val baseline = LocalDate.parse("2026-12-26")
    private val formsText by lazy {
        listOf(File("src/main/assets/forms.json"), File("src/app/src/main/assets/forms.json")).first { it.isFile }.readText()
    }

    @Test fun everyBeginningOfEveryAnswerCanBeRead() {
        val forms = Forms(formsText)
        for (kind in Kind.entries) for ((_, text) in forms.of(kind, baseline).examples) {
            var title = ""
            for (length in 0..text.length) {
                val beginning = text.take(length)
                val tool = Tool.soFar(kind, beginning)
                val next = tool?.title.orEmpty()
                assertTrue("$kind at $beginning", next.startsWith(title))
                title = next
                when (tool) {
                    is Tool.Timer -> {
                        assertEquals(numbers(beginning, "rounds").firstOrNull(), tool.rounds)
                        val times = numbers(beginning, "minutes").zip(numbers(beginning, "seconds")) { m, s -> 60 * m + s }
                        assertEquals(times, tool.steps.mapNotNull { it.seconds })
                    }
                    is Tool.Counter -> assertEquals(numbers(beginning, "goal").filter { it > 0 }, tool.counters.map { it.goal }.filter { it > 0 })
                    is Tool.Calculator -> {
                        val values = Regex("\"value\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)(?=[,}\\]])")
                            .findAll(beginning).map { it.groupValues[1].toDouble() }.toList()
                        assertEquals(values, tool.inputs.map { it.value })
                    }
                    is Tool.Dice -> {
                        assertEquals(numbers(beginning, "dice").firstOrNull(), tool.dice)
                        assertEquals(numbers(beginning, "sides").firstOrNull(), tool.sides)
                    }
                    else -> Unit
                }
            }
            assertEquals(Tool.finished(kind, text), Tool.soFar(kind, text))
        }
        val text = """{"title":"Read \"this\" \\ way \u263a","rounds":1,"steps":[{"say":"Wait","minutes":0,"seconds":0},{"say":"Go","minutes":0,"seconds":20}]}"""
        var title = ""
        for (length in 0..text.length) {
            val next = Tool.soFar(Kind.TIMER, text.take(length))?.title.orEmpty()
            assertTrue(next.startsWith(title))
            title = next
        }
        val partial = Tool.soFar(Kind.TIMER, text) as Tool.Timer
        assertEquals(partial.copy(steps = partial.steps.drop(1)), Tool.finished(Kind.TIMER, text))
    }

    private fun numbers(text: String, field: String) =
        Regex("\"$field\"\\s*:\\s*(\\d+)(?=[,}\\]])").findAll(text).map { it.groupValues[1].toInt() }.toList()

    @Test fun finishedRefusesToolsThatCannotWork() {
        val answers = mapOf(
            Kind.TIMER to """{"title":"Wait","rounds":1,"steps":[{"say":"Wait","minutes":0,"seconds":0}]}""",
            Kind.CHOOSER to """{"title":"Pick","choices":["Blue"]}""",
            Kind.CALCULATOR to """{"title":"Sum","inputs":[{"name":"bill","value":5}],"formula":"bill / people","unit":""}""",
            Kind.COUNTDOWN to """{"title":"Trip","date":"2027-02-30"}""",
            Kind.DICE to """{"title":"Roll","dice":0,"sides":6}""",
        )
        answers.forEach { (kind, text) -> assertThrows(kind.word, IllegalArgumentException::class.java) { Tool.finished(kind, text) } }
    }

    private val fares = """{"title":"Fares","unit":"$","lines":[{"name":"Ride","amount":1.50},{"name":"Refund","amount":-0.25}]}"""

    @Test fun totalLinesWaitForTheLastDigitAndFitTheForm() {
        val forms = Forms(formsText)
        val shape = forms.of(Kind.TOTAL, baseline).checker
        for (text in forms.of(Kind.TOTAL, baseline).examples.map { it.second } + fares) {
            val complete = Tool.finished(Kind.TOTAL, text) as Tool.Total
            for (i in 0..text.length) {
                val part = text.take(i)
                assertEquals(part, if (i == text.length) i else 0, shape.read(part))
                val lines = (Tool.soFar(Kind.TOTAL, part) as? Tool.Total)?.lines.orEmpty()
                assertEquals(part, complete.lines.take(part.count { it == '}' }), lines)
            }
        }
        val first = Tool.soFar(Kind.TOTAL, fares.substringBefore('}') + " ") as Tool.Total
        assertEquals(listOf(Amount("Ride", 1.5)), first.lines)
        for (i in 0..5) assertEquals(if (i == 5) 5 else 0, forms.pick.checker.read("total".take(i)))
        assertEquals(-1, shape.read("""{"title":"Fares","lines":["""))
        assertEquals(-1, shape.read("""{"title":"Fares","unit":"$","lines":[]}"""))
    }

    @Test fun aTotalNeedsAmountsAndKeepsTheFirstOfEachName() {
        val ride = """{"name":"Ride","amount":1}"""
        fun read(lines: String) = Tool.finished(Kind.TOTAL, """{"title":"Fares","unit":"$","lines":[$lines]}""") as Tool.Total
        for (lines in listOf("", """{"name":"Ride"}""", """{"name":"Ride","amount":0}""",
            """$ride,{"name":"Refund"}""", """$ride,{"name":"Refund","amount":null}""",
            """$ride,{"name":"Refund","amount":0}""", (1..9).joinToString(",") { ride.replace("Ride", "Ride $it") })) {
            assertThrows(lines, IllegalArgumentException::class.java) { read(lines) }
        }
        assertEquals(listOf(Amount("Ride", 1.0)), read("""$ride,{"name":" RIDE ","amount":9}""").lines)
    }

    @Test fun totalsAndButtonsUseTheUnitAndKeepCents() {
        val money = Tool.finished(Kind.TOTAL, fares) as Tool.Total
        assertEquals(listOf("+$1.50", "−$0.25"), money.lines.map { money.button(it) })
        assertEquals("$0", money.sum(emptyMap()))
        assertEquals("$1.50", money.sum(mapOf("Ride" to 1L)))
        assertEquals("$8", money.sum(mapOf("Ride" to 6L, "Refund" to 4L)))
        assertEquals("−$0.25", money.sum(mapOf("Refund" to 1L)))
        val points = Tool.Total("Quiz", "points", listOf(Amount("Hit", 10.0), Amount("Miss", -2.0)))
        assertEquals(listOf("+10", "−2"), points.lines.map { points.button(it) })
        assertEquals("30", points.sum(mapOf("Hit" to 3L)))
        assertEquals("0.3", Tool.Total(null, "", listOf(Amount("A", 0.1))).sum(mapOf("A" to 3L)))
    }

    @Test fun numbersTypedWhileTheModelWorksStay() {
        val json = """{"title":"Split","inputs":[{"name":"cost","value":60},{"name":"people","value":3}],"formula":"cost / people","unit":""}"""
        val saved = Saved("one", "split it", Kind.CALCULATOR, json, 1L, numbers = mapOf("cost" to "80"))
        val typed = saved.copy(numbers = mapOf("cost" to "80", "people" to "4"))
        val answer = json.replace("Split", "Dinner").replace("60", "80")
        assertEquals(mapOf("people" to "4"), typed.changed(answer, "call it Dinner", 0L, saved.numbers).numbers)
        assertTrue(typed.changed(answer, "call it Dinner", 0L).numbers.isEmpty())
        assertThrows(IllegalArgumentException::class.java) { Tool.finished(Kind.TOTAL, fares.replace("1.50", "0.004")) }
    }

    @Test fun moneyRoundsEachTapBeforeAdding() {
        val money = Tool.Total(null, "$", listOf(Amount("Ride", 0.125), Amount("Refund", -0.125)))
        assertEquals(listOf("+$0.13", "−$0.13"), money.lines.map { money.button(it) })
        assertEquals("$0.26", money.sum(mapOf("Ride" to 2L)))
        assertEquals("−$0.26", money.sum(mapOf("Refund" to 2L)))
        val points = money.copy(unit = "points")
        assertEquals("+0.125", points.button(points.lines.first()))
        assertEquals("0.25", points.sum(mapOf("Ride" to 2L)))
    }

    @Test fun totalUndoStopsAtOpeningAndStartAgainClearsTheHistory() {
        val saved = Saved("one", "daily fares", Kind.TOTAL, fares, 1L, counts = mapOf("Ride" to 2L), countDay = baseline)
        val taps = Taps()
        assertFalse(taps.canUndo)
        val ride = taps.add(saved, "Ride")
        val both = taps.add(ride, "Refund")
        assertEquals(mapOf("Ride" to 3L, "Refund" to 1L), both.countsOn(baseline.plusDays(1)))
        assertEquals(ride, taps.undo(both))
        assertEquals(saved, taps.undo(ride))
        assertEquals(saved, taps.undo(saved))
        val reset = taps.startAgain(taps.add(saved, "Refund"))
        assertTrue(reset.counts.isEmpty())
        assertFalse(taps.canUndo)
        assertEquals(reset, taps.undo(reset))
    }

    @Test fun shelfKeepsOldCountersAndChangedTotals() {
        val dir = folder.newFolder()
        File(dir, "shelf.json").writeText("""[{"id":"one","wish":"count tea","kind":"counter","json":"{\"counters\":[{\"name\":\"Tea\"}]}","madeAt":1,"counts":{"Tea":2}}]""")
        val tea = Shelf(dir).read().single()
        assertEquals(mapOf("Tea" to 2L), tea.counts)
        val taps = Taps()
        val saved = Saved("two", "fares", Kind.TOTAL, fares, 2L)
        val both = taps.add(taps.add(saved, "Ride"), "Refund")
        Shelf(dir).write(listOf(tea, both))
        assertEquals(listOf(both, tea), Shelf(dir).read())
        assertEquals("$1.25", cardValue(both, null))
        assertEquals(both, Taps().undo(both))
        val changed = both.changed(fares.replace("Ride", "ride").replace("1.50", "2").replace("Refund", "Fee").replace("-0.25", "-0.5"), "new rates", 0L)
        taps.changed(changed.tool as Tool.Total)
        assertEquals(mapOf("ride" to 1L), changed.counts)
        assertEquals("$2", cardValue(changed, null))
        assertTrue(taps.undo(changed).counts.isEmpty())
        assertFalse(taps.canUndo)
    }

    @Test fun countsFollowNamesBeforePositions() {
        val json = """{"counters":[{"name":"Coffee","goal":3},{"name":"Tea","goal":3}]}"""
        val saved = Saved("one", "drinks", Kind.COUNTER, json, 1L, counts = mapOf("Coffee" to 2L, "Tea" to 1L))
        val latte = saved.changed(json.replace("Coffee", "Latte"), "call Coffee Latte", 0L)
        assertEquals(mapOf("Latte" to 2L, "Tea" to 1L), latte.counts)
        val swapped = latte.changed("""{"counters":[{"name":"tea","goal":3},{"name":"Latte","goal":3}]}""", "swap", 0L)
        assertEquals(mapOf("Latte" to 2L, "tea" to 1L), swapped.counts)
        val only = swapped.changed("""{"counters":[{"name":"Latte","goal":3}]}""", "just Latte", 0L)
        assertEquals(mapOf("Latte" to 2L), only.counts)
        assertTrue(only.changed("""{"counters":[{"name":"Water","goal":8}]}""", "water", 0L).counts.isEmpty())
    }

    @Test fun undoFollowsRenamesReordersAndRemovals() {
        val taps = Taps()
        fun change(saved: Saved, json: String) = saved.changed(json, "change fares", 0L).also {
            taps.changed(it.tool as Tool.Total)
        }
        val ride = taps.add(Saved("one", "fares", Kind.TOTAL, fares, 1L), "Ride")
        val both = taps.add(ride, "Refund")
        val trip = change(both, fares.replace("Ride", "Trip"))
        assertEquals(mapOf("Trip" to 1L, "Refund" to 1L), trip.counts)
        val reordered = change(trip, """{"unit":"$","lines":[{"name":"Refund","amount":-0.25},{"name":"trip","amount":2}]}""")
        val only = change(reordered, """{"unit":"$","lines":[{"name":"trip","amount":2}]}""")
        assertEquals(mapOf("trip" to 1L), only.counts)
        assertTrue(taps.undo(only).counts.isEmpty())
        assertFalse(taps.canUndo)
        taps.add(ride, "Refund")
        assertEquals(ride, taps.undo(ride))
    }

    @Test fun exactNamesGetTheirOwnTapsBeforeCaseMatches() {
        val json = """{"lines":[{"name":"I","amount":1},{"name":"ı","amount":1}]}"""
        val taps = Taps()
        val one = taps.add(Saved("one", "letters", Kind.TOTAL, json, 1L), "I")
        val both = taps.add(taps.add(one, "ı"), "ı")
        val swapped = both.changed("""{"lines":[{"name":"ı","amount":1},{"name":"i","amount":1}]}""", "swap", 0L)
        taps.changed(swapped.tool as Tool.Total)
        assertEquals(mapOf("i" to 1L, "ı" to 2L), swapped.counts)
        val only = swapped.changed("""{"lines":[{"name":"i","amount":1}]}""", "one", 0L)
        taps.changed(only.tool as Tool.Total)
        assertEquals(mapOf("i" to 1L), only.counts)
        assertTrue(taps.undo(only).counts.isEmpty())
        assertFalse(taps.canUndo)
    }

    @Test fun unicodeDigitsAreReadInWishesAndNumbers() {
        val counter = Tool.Counter(null, listOf(Count("Coffee", 3)))
        for (digit in listOf("３", "٣")) {
            val sentence = "count $digit coffees a day"
            assertEquals("$digit coffees", sentence.substring(marks(sentence, counter).single()))
            assertEquals(3.5, typedNumber("$digit.٥")!!, 0.0)
            assertEquals(6.0, Formula.value("$digit * ２", emptyMap()), 0.0)
        }
        assertEquals(1234.5, typedNumber("１,٢٣٤.٥", commaDecimals = false)!!, 0.0)
    }

    @Test fun marksOnlyWordsAlreadyInTheTool() {
        fun check(sentence: String, tool: Tool, vararg wanted: String) {
            assertEquals(sentence, wanted.toList(), marks(sentence, tool).map { sentence.substring(it) })
        }
        val wish = "Leo's chores: dishes $1, dog walk $2, car wash $5"
        val total = Tool.Total("Leo's chores", "$", listOf(Amount("Dishes", 1.0), Amount("Dog_walk", 2.0), Amount("Car-wash", 5.0)))
        check(wish, total.copy(lines = total.lines.take(1)), "dishes $1")
        check(wish, total, "dishes $1", "dog walk $2", "car wash $5")
        check("20 seconds of push-ups, rest for 2 minutes, 8 rounds",
            Tool.Timer(null, 8, listOf(Step("Push ups", 20), Step("Rest", 120))), "20 seconds of push-ups", "rest for 2 minutes")
        check("count 3 coffees a day", Tool.Counter(null, listOf(Count("Coffee", 3))), "3 coffees")
        check("tea and 3 coffees", Tool.Counter(null, listOf(Count("Tea", 0), Count("Coffees", 3))), "tea", "3 coffees")
        check("pick Ann or Bob", Tool.Chooser(null, listOf("ANN", "Bob", "Eva")), "Ann", "Bob")
        check("pack sunglasses, keys and notebooks", Tool.Checklist(null, listOf("Glass", "Key", "Book", "Coat")), "keys")
        check("split a £58 bill between 4 people", Tool.Calculator(null, listOf(Input("bill", 58.0), Input("people", 4.0)),
            "bill/people", "each"), "£58 bill", "4 people")
        check("days until March 5", Tool.Countdown("March", baseline))
        check("roll two dice", Tool.Dice("Dice", 2, 6))
        val ride = Tool.Total(null, "€", listOf(Amount("Ride", 1.5)))
        check("ride is worth €1.50", ride, "ride is worth €1.50")
        check("ride is now worth €1.50", ride, "ride")
        check("ride €2, pass €1.50", ride, "ride")
        check("ride_home €1.50", ride.copy(lines = listOf(Amount("Ride home", 1.5))), "ride_home €1.50")
    }

    @Test fun formulaReadsArithmetic() {
        assertEquals(11.0, Formula.value("3 + 4 * 2", emptyMap()), 0.0)
        assertEquals(3.5, Formula.value("(3 + 4) / 2", emptyMap()), 0.0)
        assertEquals(-3.0, Formula.value("-Bill - -2", mapOf("BILL" to 5.0)), 0.0)
        assertEquals(5.0, Formula.value("BILL", mapOf("bill" to 5.0)), 0.0)
        for (text in listOf("(1 + 2", "1 +", "*")) {
            assertThrows(IllegalArgumentException::class.java) { Formula.value(text, emptyMap()) }
        }
    }

    @Test fun divisionByZeroCannotBeHiddenByAnotherDivision() {
        assertTrue(Formula.value("1 / (1 / (x - 2))", mapOf("x" to 2.0)).isNaN())
        assertTrue(Formula.value("5 / -0", emptyMap()).isNaN())
    }

    @Test fun aDividingFieldMayStartAtZero() {
        val calc = Tool.finished(Kind.CALCULATOR, """{"inputs":[{"name":"bill","value":58},{"name":"people","value":0}],"formula":"bill / people"}""")
        assertEquals(2, (calc as Tool.Calculator).inputs.size)
    }

    @Test fun typedNumbersAreReadAsTheyAreMeant() {
        val asked = mapOf("1,000" to 1000.0, "1,234,567.5" to 1_234_567.5, "1,5" to 1.5, "0,125" to 0.125, "58" to 58.0, " 7.25 " to 7.25, "-1,000" to -1000.0)
        asked.forEach { (text, number) -> assertEquals(text, number, typedNumber(text, commaDecimals = false)!!, 0.0) }
        assertEquals(1.0, typedNumber("1,000", commaDecimals = true)!!, 0.0)
        for (text in listOf("", "1,00,0", "12a", "1.000,50")) assertNull(text, typedNumber(text, commaDecimals = false))
    }

    @Test fun calculatorChangesStartWithTheFieldsAndEndWithTheAnswer() {
        val json = """{"title":"Split","inputs":[{"name":"bill","value":60},{"name":"people","value":3},{"name":"tip","value":2}],"formula":"(bill + tip) / people","unit":"each"}"""
        val saved = Saved("one", "split", Kind.CALCULATOR, json, 1L,
            numbers = mapOf("people" to "4.0", "bill" to "61,5", "tip" to "oops"))
        val current = """{"title":"Split","inputs":[{"name":"bill","value":61.5},{"name":"people","value":4},{"name":"tip","value":2}],"formula":"(bill + tip) / people","unit":"each"}"""
        assertEquals(current, saved.jsonForChange())
        val answer = current.replace("4}", "5}")
        val changed = saved.changed(answer, "one more person", 0L)
        assertTrue(changed.numbers.isEmpty())
        assertEquals(answer, changed.jsonForChange())
        assertEquals("12.7", cardValue(changed, null))
        assertEquals(json, saved.copy(numbers = mapOf("people" to "NaN", "bill" to "1e999")).jsonForChange())
        assertEquals(fares, Saved("two", "fares", Kind.TOTAL, fares, 1L).jsonForChange())
    }

    @Test fun moneyKeepsItsSignOnlyWhereTheResultIsMoney() {
        val json = """{"title":"Taxi","inputs":[{"name":"fare","value":30}],"formula":"fare / 3","unit":"each"}"""
        val dollars = Saved("one", "share a $30 taxi between 3", Kind.CALCULATOR, json, 1L)
        assertEquals("$", dollars.sign)
        val euros = dollars.changed(json, "it was €30", 0L)
        assertEquals("€", euros.changed(json.replace("3\"", "5\""), "we are five", 0L).sign)
        for (unit in listOf("each", "per person", "to pay", "amount", "Tip", "", "$", null)) assertEquals("$", signOfResult("$", unit))
        for (unit in listOf("percent", "cm", "euros", "dollars per 100g", "price percent", "people", "%")) assertNull(unit, signOfResult("$", unit))
        assertNull(signOfResult(null, "each"))
    }

    @Test fun timerReadsExactWholeNumbersInRange() {
        fun timer(rounds: String, minutes: String, seconds: String) = Tool.finished(Kind.TIMER,
            """{"rounds":$rounds,"steps":[{"say":"Wait","minutes":$minutes,"seconds":$seconds}]}""") as Tool.Timer

        val longest = timer("999", "1440", "0")
        assertEquals(999, longest.rounds)
        assertEquals(86_400, longest.steps.single().seconds)
        assertEquals(61, timer("1e0", "1.0", "1").steps.single().seconds)
        for (rounds in listOf("0", "1000", "4294967297", "1.0000000000000000001")) {
            assertThrows(IllegalArgumentException::class.java) { timer(rounds, "0", "1") }
        }
        assertThrows(IllegalArgumentException::class.java) { timer("1", "1440", "1") }
        assertThrows(IllegalArgumentException::class.java) { timer("1", "-1", "59") }
        assertThrows(IllegalArgumentException::class.java) { timer("1", "1073741824", "1") }
        assertThrows(IllegalArgumentException::class.java) { timer("1", "0", "1.5") }
        assertThrows(IllegalArgumentException::class.java) {
            Tool.finished(Kind.DICE, """{"dice":4294967297,"sides":6}""")
        }
        assertThrows(IllegalArgumentException::class.java) {
            Tool.finished(Kind.COUNTER, """{"counters":[{"name":"Tea","goal":1.5}]}""")
        }
    }

    @Test fun namesAreTrimmedAndListsKeepTheFirstOfEachName() {
        val names = """[" Tea ","TEA","  "," Coffee"]"""
        assertEquals(Tool.Chooser("Drinks", listOf("Tea", "Coffee")),
            Tool.finished(Kind.CHOOSER, """{"title":" Drinks ","choices":$names}"""))
        assertEquals(Tool.Checklist(null, listOf("Tea", "Coffee")),
            Tool.finished(Kind.CHECKLIST, """{"items":$names}"""))
        assertEquals(Tool.Counter(null, listOf(Count("Tea", 2), Count("Coffee", 3))),
            Tool.finished(Kind.COUNTER, """{"counters":[{"name":" Tea ","goal":2},{"name":"TEA","goal":9},{"name":" "},{"name":" Coffee","goal":3}]}"""))
        val calc = Tool.finished(Kind.CALCULATOR, """{"inputs":[{"name":" Bill ","value":8}],"formula":"bill/2"}""") as Tool.Calculator
        assertEquals(listOf(Input("Bill", 8.0)), calc.inputs)
        assertThrows(IllegalArgumentException::class.java) {
            Tool.finished(Kind.CALCULATOR, """{"inputs":[{"name":" ","value":5}],"formula":"1+1"}""")
        }
        assertThrows(IllegalArgumentException::class.java) {
            Tool.finished(Kind.CHOOSER, """{"choices":[" Tea ","tea",""]}""")
        }
    }

    @Test fun formsKeepTheExamplesAndMoveTheDates() {
        val forms = Forms(formsText)
        val json = JSONObject(formsText)
        fun same(expected: JSONObject, form: Form, shape: String) {
            assertEquals(expected.getString("system"), form.system)
            assertEquals(expected.getString(shape), form.shape)
            val examples = expected.getJSONArray("examples")
            assertEquals(List(examples.length()) {
                examples.getJSONArray(it).let { pair -> pair.getString(0) to pair.getString(1) }
            }, form.examples)
        }
        same(json.getJSONObject("pick"), forms.pick, "regex")
        Kind.entries.forEach { same(json.getJSONObject("kinds").getJSONObject(it.word), forms.of(it, baseline), "schema") }
        for (kind in Kind.entries) {
            val all = forms.of(kind, baseline)
            val new = all.forNew()
            assertEquals(all.system to all.shape, new.system to new.shape)
            assertEquals(all.examples.filterNot { "Change it: " in it.first }, new.examples)
            assertTrue(new.examples.isNotEmpty() && new.examples.size < all.examples.size)
        }
        fun dates(today: String, newYear: String, march: String, later: String) {
            val form = forms.of(Kind.COUNTDOWN, LocalDate.parse(today))
            assertTrue(form.system.contains("Today is $today."))
            assertEquals(listOf(newYear, march, later), form.examples.map { JSONObject(it.second).getString("date") })
            assertTrue(form.examples.last().first.contains("\"date\":\"$march\""))
        }
        dates("2027-02-01", "2028-01-01", "2027-03-05", "2027-03-06")
        dates("2027-03-05", "2028-01-01", "2028-03-05", "2028-03-06")
    }

    @Test fun timerChangesStepAndRoundAtTheirBorders() {
        val timer = Tool.Timer("Push-ups", 2, listOf(Step("Push-ups", 20), Step("Rest", 10)))
        assertEquals(60_000L, timer.wholeMs)
        fun at(ms: Long, round: Int, step: Int, left: Long) {
            val place = timer.place(ms)
            assertEquals(Triple(round, step, left), Triple(place.round, place.step, place.leftMs))
            assertEquals((left + 999) / 1_000, place.seconds)
            assertEquals(left == 0L, place.done)
        }
        at(-1, 1, 0, 20_000)
        at(0, 1, 0, 20_000)
        at(19_999, 1, 0, 1)
        at(20_000, 1, 1, 10_000)
        at(29_999, 1, 1, 1)
        at(30_000, 2, 0, 20_000)
        at(59_999, 2, 1, 1)
        at(60_000, 2, 1, 0)
        at(125_000, 2, 1, 0)
    }

    @Test fun timerRunSurvivesItsBootAndKeepsItsPlaceWithTheSameNumberOfSteps() {
        val dir = folder.newFolder()
        val text = """{"title":"Timer","rounds":2,"steps":[{"say":"Go","minutes":0,"seconds":20}]}"""
        val run = TimerRun(startedAt = 200L, spent = 400L, boot = 4)
        val saved = Saved("timer", "wish", Kind.TIMER, text, 1L, run = run)
        Shelf(dir).write(listOf(saved))
        val loaded = Shelf(dir).read().single()
        assertEquals(saved, loaded)
        assertEquals(700L, loaded.run?.onBoot(4)?.elapsed(500L))
        assertNull(loaded.run?.onBoot(5))
        assertEquals(400L, run.copy(startedAt = null).onBoot(5)?.elapsed(500L))
        val continued = TimerRun(startedAt = 500L, spent = 700L, boot = 4)
        assertEquals(continued, loaded.changed(text.replace("Timer", "New title"), "title", 500L).run)
        assertEquals(continued, loaded.changed(text.replace("20", "30"), "longer step", 500L).run)
        assertEquals(continued, loaded.changed(text.replace("rounds\":2", "rounds\":3"), "more rounds", 500L).run)
    }

    @Test fun timerEditsKeepTheStepAndLeaveAtLeastOneSecond() {
        val old = Tool.Timer("Workout", 4, listOf(Step("Go", 20), Step("Rest", 10)))
        val run = TimerRun(startedAt = 1_000L, spent = 80_000L, boot = 4)
        val now = 8_350L // Round 3, 7.35 seconds into Rest.
        val longer = old.copy(steps = listOf(Step("Go", 10), Step("Rest", 15)))
        val continued = run.changed(old, longer, now)!!
        assertEquals(TimerRun(now, 67_350L, 4), continued)
        assertEquals(TimerPlace(3, 1, 7_150L, 15_000L), longer.place(continued.elapsed(now + 500)))

        val shorter = old.copy(steps = listOf(Step("Go", 20), Step("Rest", 5)))
        assertEquals(TimerRun(now, 74_000L, 4), run.changed(old, shorter, now))
        val oneSecond = old.copy(steps = listOf(Step("Go", 20), Step("Rest", 1)))
        assertEquals(TimerRun(now, 62_000L, 4), run.changed(old, oneSecond, now))
        val nearEnd = TimerRun(spent = 29_950L)
        assertEquals(29_000L, nearEnd.changed(old, old.copy(rounds = 5), now)?.spent)
        assertEquals(TimerRun(now, 57_350L, 4), run.changed(old, old.copy(rounds = 2), now))
        assertEquals(TimerRun(now, 87_350L, 4), run.changed(old, old.copy(rounds = 6), now))
        val paused = TimerRun(spent = 87_350L, boot = 4)
        assertEquals(TimerRun(spent = 67_350L, boot = 4), paused.changed(old, longer, now))
        assertNull(run.changed(old, old.copy(steps = old.steps.take(1)), now))
        assertNull(run.changed(old, old.copy(rounds = 6), 41_000L))
        assertNull(TimerRun(spent = old.wholeMs).changed(old, longer, now))
    }

    @Test fun dailyCountsStartOverTogetherOnAnotherDay() {
        val json = """{"title":"Drinks","counters":[{"name":"Coffee","goal":3},{"name":"Tea"}]}"""
        val drinks = Saved("one", "three a day", Kind.COUNTER, json, 1L)
            .counted("Coffee", 2, baseline).counted("Tea", 1, baseline)
        val shelf = Shelf(folder.newFolder())
        shelf.write(listOf(drinks))
        val loaded = shelf.read().single()
        assertEquals(drinks, loaded)
        assertEquals(mapOf("Coffee" to 2L, "Tea" to 1L), loaded.countsOn(baseline))
        val tomorrow = baseline.plusDays(1)
        assertTrue(loaded.countsOn(tomorrow).isEmpty())
        assertTrue(loaded.countsOn(baseline.minusDays(1)).isEmpty())
        val first = loaded.counted("Coffee", 1, tomorrow)
        assertEquals(mapOf("Coffee" to 1L), first.countsOn(tomorrow))
        assertEquals(tomorrow, first.countDay)
        assertEquals(2L, first.counted("Coffee", 1, tomorrow).counts["Coffee"])
        shelf.write(listOf(drinks.copy(countDay = null)))
        assertEquals(drinks.counts, shelf.read().single().countsOn(tomorrow))
    }

    @Test fun dailyWordsCanBeInTheWishChangeOrTitleButMustBeWholeWords() {
        val json = """{"title":"Drinks","counters":[{"name":"Tea"}]}"""
        val tea = Saved("one", "count tea", Kind.COUNTER, json, 1L).counted("Tea", 2, baseline)
        val tomorrow = baseline.plusDays(1)
        for (phrase in listOf("a day", "PER DAY", "each day", "every Day", "daily", "Today")) {
            assertTrue(tea.copy(wish = "Tea, $phrase!").countsOn(tomorrow).isEmpty())
            assertTrue(tea.copy(words = "Count $phrase").countsOn(tomorrow).isEmpty())
            assertTrue(tea.copy(json = json.replace("Drinks", phrase)).countsOn(tomorrow).isEmpty())
        }
        val ordinary = tea.copy(words = "Every daylight hour, super day, todays, nondaily")
        assertEquals(2L, ordinary.countsOn(tomorrow)["Tea"])
        assertEquals(3L, ordinary.counted("Tea", 1, tomorrow).counts["Tea"])
    }

    @Test fun theBlanksComeFromTheSentenceAndTheirOrderFromTheModel() {
        fun blanks(kind: Kind, words: String, there: Int = 0) = Flights(words).blanks(kind, there)
        assertEquals(3, blanks(Kind.TOTAL, "Leo's chores: dishes $1, dog walk $2, car wash $5"))
        assertEquals(1, blanks(Kind.TOTAL, "Leo's chores: dishes $1, dog walk $2, car wash $5", 2))
        assertEquals(0, blanks(Kind.TOTAL, "swear jar: $1 for each swear", 2))
        assertEquals(2, blanks(Kind.TIMER, "20 seconds of push-ups, 10 seconds rest, 8 rounds"))
        assertEquals(1, blanks(Kind.TIMER, "1 hour 30 minutes for the roast"))
        assertEquals(1, blanks(Kind.TIMER, "tea time"))
        assertEquals(1, blanks(Kind.COUNTER, "count my coffees, three a day"))
        assertEquals(2, blanks(Kind.CALCULATOR, "split a $58 pizza dinner between 4 people"))
        assertEquals(3, blanks(Kind.CHOOSER, "who walks the dog: Leo, Mia or Sam"))
        assertEquals(3, blanks(Kind.CHOOSER, "draw one of these names out of a hat, fern, clover or moss"))
        assertEquals(5, blanks(Kind.CHECKLIST, "a, b, c, d, e, f, g"))
        val sentence = "Leo's chores: dishes $1, dog walk $2, car wash $5"
        val total = Tool.finished(Kind.TOTAL, """{"title":"Chores","unit":"$","lines":[{"name":"Car wash","amount":5},{"name":"Dishes","amount":1}]}""")
        assertEquals(listOf("car wash $5", "dishes $1"), parts(total).map { sentence.substring(marks(sentence, it).single()) })
        val timer = Tool.Timer("Push-ups", 8, listOf(Step("Push-ups", 20), Step("Rest", null)))
        assertEquals(1, parts(timer).size)
        assertEquals(emptyList<Tool>(), parts(Tool.Dice("Dice", 2, 6)))
        assertEquals(emptyList<Tool>(), parts(null))
    }

    @Test fun aTypedNumberKeepsItsMeaningWhenTheRegionChanges() {
        val before = Locale.getDefault()
        try {
            val json = """{"title":"Share","inputs":[{"name":"cost","value":58},{"name":"people","value":4}],"formula":"cost / people","unit":""}"""
            val saved = Saved("one", "split", Kind.CALCULATOR, json, 1L, numbers = mapOf("cost" to "1,000", "people" to "2,5"), commas = setOf("people"))
            for (region in listOf(Locale.US, Locale.GERMANY)) {
                Locale.setDefault(region)
                assertTrue(saved.jsonForChange().contains(""""name":"cost","value":1000}"""))
                assertTrue(saved.jsonForChange().contains(""""name":"people","value":2.5}"""))
            }
            assertEquals(1.0, typedNumber("1,000")!!, 0.0)
            Locale.setDefault(Locale.US)
            assertEquals(1000.0, typedNumber("1,000")!!, 0.0)
            val dir = folder.newFolder()
            Shelf(dir).write(listOf(saved))
            assertEquals(listOf(saved), Shelf(dir).read())
        } finally {
            Locale.setDefault(before)
        }
    }

    @Test fun shelfKeepsWhatWasUsedAndPutsBrokenFilesAside() {
        val dir = folder.newFolder()
        val shelf = Shelf(dir)
        fun saved(kind: Kind, json: String, at: Long = 1L) = Saved(kind.word, "wish", kind, json, at)
        val count = saved(Kind.COUNTER, """{"title":"Things","counters":[{"name":"Coffee","goal":3},{"name":"Tea","goal":2}]}""")
            .copy(counts = mapOf("Coffee" to 2L, "Tea" to 1L))
        val changed = count.changed("""{"title":"Things","counters":[{"name":"Coffee","goal":5},{"name":"Water","goal":8}]}""", "change my drinks", 0L)
        assertEquals(mapOf("Coffee" to 2L), changed.counts)
        assertEquals(mapOf("tea" to 1L), count.changed("""{"title":"Things","counters":[{"name":"tea"}]}""", "only tea", 0L).counts)
        val check = saved(Kind.CHECKLIST, """{"title":"Pack","items":["Keys","Lead"]}""", 2).copy(ticks = setOf("Keys", "Lead"))
            .changed("""{"title":"Pack","items":["Keys","Book"]}""", "take a book", 0L)
        assertEquals(setOf("Keys"), check.ticks)
        assertEquals(setOf("keys"), check.changed("""{"title":"Pack","items":["keys","Map"]}""", "a map instead of the book", 0L).ticks)
        val chooser = saved(Kind.CHOOSER, """{"choices":["Heads","Tails"]}""", 3).copy(pick = "Heads")
        val dice = saved(Kind.DICE, """{"dice":2,"sides":6}""", 4).copy(roll = listOf(3, 6))
        val calc = saved(Kind.CALCULATOR, """{"inputs":[{"name":"bill","value":58}],"formula":"bill / 4"}""", 5)
            .copy(numbers = mapOf("bill" to "42.00"))
        val newestFirst = listOf(calc, dice, chooser, check, changed)
        shelf.write(listOf(count))
        shelf.write(newestFirst.reversed())
        assertEquals(newestFirst, Shelf(dir).read())
        File(dir, "shelf.json").writeText("broken")
        assertEquals(emptyList<Saved>(), Shelf(dir).read())
        assertTrue(dir.listFiles()!!.any { it.name.endsWith(".broken") && it.readText() == "broken" })
    }

    @Test fun shelfKeepsUnreadableRowsAlongsideEditedTools() {
        val dir = folder.newFolder()
        val file = File(dir, "shelf.json")
        val dice = Saved("one", "roll", Kind.DICE, """{"dice":2,"sides":6}""", 1L)
        val check = Saved("two", "pack", Kind.CHECKLIST, """{"items":["Keys"]}""", 2L)
        val future = """{"id":"future","kind":"future","data":[{"words":"a, [b] and \"c\"","number":12345678901234567890.001}]}"""
        val broken = """{"id":"broken","kind":"dice","json":"{"}"""
        Shelf(dir).write(listOf(dice, check))
        val rows = JSONArray(file.readText())
        file.writeText("[${rows.getJSONObject(0)},$future,null,$broken,${rows.getJSONObject(1)}]")

        val shelf = Shelf(dir)
        assertEquals(listOf(check, dice), shelf.read())
        val edited = dice.copy(roll = listOf(1, 3))
        shelf.write(listOf(edited))
        val rewritten = file.readText()
        assertTrue(rewritten.contains(future))
        assertTrue(rewritten.contains(broken))
        assertEquals(4, JSONArray(rewritten).length())
        assertEquals(listOf(edited), Shelf(dir).read())
    }
}
