package io.github.johnrocky.tinytools

import android.content.ContextWrapper
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit

@RunWith(AndroidJUnit4::class)
class AheadTest {
    private data class Call(val name: String, val time: Long = SystemClock.uptimeMillis())

    private class Recorder : ToolMaker {
        val calls = CopyOnWriteArrayList<Call>()
        val names get() = calls.map { it.name }
        @Volatile var slow: String? = null
        @Volatile var failure: Throwable? = null
        @Volatile var kind: Kind? = null
        @Volatile var gate: CountDownLatch? = null

        private fun record(name: String, stopped: () -> Boolean) {
            calls.add(Call(name))
            val until = SystemClock.uptimeMillis() + 5000
            while (slow == name && !stopped()) {
                check(SystemClock.uptimeMillis() < until) { "Still waiting for $name" }
                SystemClock.sleep(5)
            }
            if (stopped()) {
                calls.add(Call("cancelled $name"))
                throw Maker.Stopped()
            }
            failure?.let { throw it }
            calls.add(Call("done $name"))
        }

        override fun prepare(kind: Kind?) { calls.add(Call("prepare $kind")) }
        override fun stop() { calls.add(Call("stop")) }
        override fun ahead(wish: String, stopped: () -> Boolean, onKind: (Kind) -> Unit) {
            gate?.let {
                calls.add(Call("asked $wish"))
                check(it.await(4, TimeUnit.SECONDS))
            }
            kind?.let(onKind)
            record("ahead $wish", stopped)
        }

        override fun make(wish: String, stopped: () -> Boolean, onKind: (Kind) -> Unit, onText: (String) -> Unit): Maker.Made {
            record("make $wish", stopped)
            onKind(Kind.DICE)
            return Maker.Made(Kind.DICE, """{"title":"Dice","dice":2,"sides":6}""", 0, 0, 0)
        }

        override fun change(kind: Kind, json: String, words: String, stopped: () -> Boolean, onText: (String) -> Unit): Maker.Made {
            record("change $words", stopped)
            return Maker.Made(kind, json, 0, 0, 0)
        }
    }

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val maker = Recorder()
    private lateinit var shop: Workshop
    private lateinit var dir: File

    private fun <T> main(block: () -> T): T {
        val task = FutureTask<T> { block() }
        instrumentation.runOnMainSync(task)
        return task.get()
    }

    private fun state(value: ModelState) {
        Workshop::class.java.getDeclaredMethod("setModelState", ModelState::class.java).apply { isAccessible = true }.invoke(shop, value)
    }

    @Before
    fun setup() {
        val app = instrumentation.targetContext
        dir = File(app.cacheDir, "ahead-${System.nanoTime()}").apply { mkdirs() }
        main {
            shop = Workshop(object : ContextWrapper(app) {
                override fun getFilesDir() = dir
            })
            Workshop::class.java.getDeclaredField("maker").apply { isAccessible = true }.set(shop, maker)
            state(ModelState.Ready)
        }
    }

    private fun executor(name: String) = Workshop::class.java.getDeclaredField(name).apply { isAccessible = true }.get(shop) as ExecutorService

    @After
    fun close() {
        main { shop.back() }
        for (name in listOf("worker", "writer")) {
            val service = executor(name)
            service.shutdown()
            assertTrue(service.awaitTermination(6, TimeUnit.SECONDS))
        }
        dir.deleteRecursively()
    }

    private fun type(words: String) = main { shop.homeWords = words }
    private fun waitFor(name: String) {
        val until = SystemClock.uptimeMillis() + 4000
        while (name !in maker.names && SystemClock.uptimeMillis() < until) SystemClock.sleep(10)
        assertTrue("Missing $name in ${maker.calls}", name in maker.names)
    }

    private fun drain() {
        executor("worker").submit {}.get(5, TimeUnit.SECONDS)
        main { Unit }
    }

    @Test
    fun pauseAndTypeOn() {
        maker.slow = "ahead two dice"
        type("one die")
        SystemClock.sleep(150)
        val start = SystemClock.uptimeMillis()
        type("  two dice ")
        waitFor("ahead two dice")
        assertTrue(maker.calls.first().time - start >= 400)
        SystemClock.sleep(450)
        assertEquals(listOf("ahead two dice"), maker.names)
        type("two dice please")
        waitFor("done ahead two dice please")
        val names = maker.names
        assertEquals(1, names.count { it == "stop" })
        assertTrue("cancelled ahead two dice" in names)
        assertTrue(names.indexOf("prepare null") in 1 until names.indexOf("ahead two dice please"))
    }

    @Test
    fun sendWaitsForTheSameWords() {
        maker.slow = "ahead two dice"
        type(" two dice")
        waitFor("ahead two dice")
        main { shop.send("two dice  ") }
        SystemClock.sleep(100)
        assertEquals(listOf("ahead two dice"), maker.names)
        maker.slow = null
        drain()
        assertEquals(listOf("ahead two dice", "done ahead two dice", "make two dice", "done make two dice"), maker.names)
        assertEquals("two dice", main { shop.current?.wish })
    }

    @Test
    fun theKindShowsBeforeTheRestIsReady() {
        maker.kind = Kind.DICE
        maker.slow = "ahead two dice"
        type("two dice")
        waitFor("ahead two dice")
        main { shop.send("two dice") }
        assertEquals(Kind.DICE, main { shop.making?.kind })
        assertEquals(listOf("ahead two dice"), maker.names)
        maker.slow = null
        drain()
        assertEquals("two dice", main { shop.current?.wish })
    }

    @Test
    fun theKindShowsWhenItComesAfterSend() {
        val gate = CountDownLatch(1)
        maker.gate = gate
        maker.kind = Kind.DICE
        maker.slow = "ahead two dice"
        type("two dice")
        waitFor("asked two dice")
        main { shop.send("two dice") }
        assertNull(main { shop.making?.kind })
        gate.countDown()
        waitFor("ahead two dice")
        assertEquals(Kind.DICE, main { shop.making?.kind })
        maker.slow = null
        drain()
        assertEquals("two dice", main { shop.current?.wish })
    }

    @Test
    fun aCardTappedTooLateDoesNotMoveTheAnswer() {
        maker.slow = "make two dice"
        main {
            shop.send("two dice")
            shop.open("another card")
        }
        waitFor("make two dice")
        assertNull(main { shop.selected })
        maker.slow = null
        drain()
        assertEquals("two dice", main { shop.current?.wish })
    }

    @Test
    fun sendOtherWordsStopsThePick() {
        maker.slow = "ahead two dice"
        type("two dice")
        waitFor("ahead two dice")
        main { shop.send("three dice") }
        drain()
        assertTrue("cancelled ahead two dice" in maker.names)
        assertTrue(maker.names.indexOf("stop") in 1 until maker.names.indexOf("make three dice"))
        assertEquals("three dice", main { shop.current?.wish })
    }

    @Test
    fun backAndSendAgain() {
        maker.slow = "make two dice"
        main { shop.send("two dice") }
        waitFor("make two dice")
        main {
            shop.back()
            shop.homeWords = "three dice"
            shop.send(shop.homeWords)
        }
        drain()
        assertTrue("cancelled make two dice" in maker.names)
        assertEquals(1, maker.names.count { it == "stop" })
        assertEquals("three dice", main { shop.current?.wish })
    }

    @Test
    fun backWhileSendIsWaiting() {
        maker.slow = "ahead two dice"
        type("two dice")
        waitFor("ahead two dice")
        main {
            shop.send(shop.homeWords)
            shop.back()
            shop.send("three dice")
        }
        drain()
        assertEquals(1, maker.names.count { it == "stop" })
        assertTrue("make two dice" !in maker.names)
        assertEquals("three dice", main { shop.current?.wish })
    }

    @Test
    fun fiveUntilEmptyOrSend() {
        fun five(from: Int) {
            for (i in from until from + 5) {
                type("$i dice")
                waitFor("done ahead $i dice")
            }
            type("${from + 5} dice")
            SystemClock.sleep(2200)
            drain()
            assertTrue("ahead ${from + 5} dice" !in maker.names)
        }
        five(1)
        type("")
        five(7)
        assertEquals(10, maker.names.count { it.startsWith("ahead ") })
        main { shop.send(shop.homeWords) }
        drain()
        main { shop.back() }
        type("more dice")
        waitFor("done ahead more dice")
    }

    @Test
    fun theThirdTryWaitsLonger() {
        for (i in 1..2) {
            type("$i dice")
            waitFor("done ahead $i dice")
        }
        val start = SystemClock.uptimeMillis()
        type("3 dice")
        waitFor("ahead 3 dice")
        assertTrue(maker.calls.last { it.name == "ahead 3 dice" }.time - start >= 700)
    }

    @Test
    fun onlyAtHomeAfterTwoWordsAndReady() {
        main { state(ModelState.Opening) }
        type("two dice")
        SystemClock.sleep(550)
        main { state(ModelState.Ready) }
        type("  dice  ")
        SystemClock.sleep(550)
        main { shop.send("two dice") }
        drain()
        assertEquals(Kind.DICE, main { shop.current?.kind })
        main { shop.changeWords = "five dice" }
        SystemClock.sleep(550)
        drain()
        assertEquals(listOf("make two dice", "done make two dice"), maker.names)
    }

    @Test
    fun failureIsSilentAndRestorationDoesNotStartAgain() {
        maker.failure = Maker.NotATool()
        type("two dice")
        waitFor("ahead two dice")
        drain()
        assertNull(main { shop.message })
        main { shop.send(shop.homeWords) }
        drain()
        assertEquals("two dice", main { shop.homeWords })
        SystemClock.sleep(550)
        drain()
        assertEquals(listOf("ahead two dice", "make two dice"), maker.names)
    }

    @Test
    fun stuckDisablesTheModel() {
        maker.failure = Maker.Stuck()
        type("two dice")
        waitFor("ahead two dice")
        drain()
        assertEquals(false, main { (shop.modelState as? ModelState.Failed)?.retry })
    }
}
