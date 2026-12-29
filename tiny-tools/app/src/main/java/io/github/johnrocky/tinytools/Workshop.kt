package io.github.johnrocky.tinytools

import android.app.Application
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.VibratorManager
import android.provider.Settings
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONObject
import java.io.File
import java.time.LocalDate
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class TinyTools : Application() {
    internal val workshop by lazy { Workshop(this) }
}

internal sealed interface ModelState {
    data class Missing(val message: String? = null) : ModelState
    data class Downloading(val bytes: Long) : ModelState
    data object Stopping : ModelState
    data object Opening : ModelState
    data object Ready : ModelState
    data class Failed(val message: String, val retry: Boolean = true) : ModelState
}

/** A sentence that is becoming a tool, or a change of the tool [id]. [since] is when the model began with it, 0 while the model is not there yet. */
internal data class Making(val words: String, val id: String?, val since: Long, val kind: Kind?, val tool: Tool? = null, val stepsReady: Boolean = false)
internal enum class ReadyLine { MADE, CHANGED }
internal class Highlight(val before: Tool)
private class Work {
    @Volatile var cancelled = false
    var kind: Kind? = null // of a sentence asked ahead; main thread only
    private var running: ToolMaker? = null

    // The worker cannot leave this job and enter another during stop().
    fun cancel() = synchronized(this) {
        cancelled = true
        running?.stop()
    }

    fun <T> perform(active: ToolMaker, task: () -> T): Result<T>? {
        synchronized(this) {
            if (cancelled) return null
            running = active
        }
        return try {
            runCatching { task() }
        } finally {
            synchronized(this) { running = null }
        }
    }
}
private const val TAG = "TinyTools"
private const val DOWNLOAD_FIRST = "Download the model first."

/** How long a sentence must be left alone before the model begins with it: longer each time, so that someone who stops after every word does not keep the GPU busy. */
private val PAUSES_MS = longArrayOf(400, 400, 700, 1_200, 2_000)

/** No opening of the model and no answer takes this long; [Maker] itself gives up after three minutes. */
private val LONGEST_MS = if (BuildConfig.CPU) 1_800_000L else 240_000L

internal class Workshop(private val app: Context) {
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "Tool maker") }
    private val writer = Executors.newSingleThreadExecutor { Thread(it, "Tool shelf") }
    @Volatile private var shelfVersion = 0L
    private val model = ModelFile(app)
    private val shelf = Shelf(app.filesDir)
    private val alarms = TimerAlarms(app, main, ::timerCue)
    private val boot = Settings.Global.getInt(app.contentResolver, Settings.Global.BOOT_COUNT, -1)
    private val cued = mutableMapOf<String, Long>()
    private var tone: ToneGenerator? = null
    @Volatile private var maker: ToolMaker? = null
    private var transfer: Work? = null
    private var job: Work? = null
    private var preview: Pair<String, Work>? = null
    private var runs = 0
    private val pause = Runnable { ahead() }
    private var focused: Pair<String?, Kind?>? = null

    var modelState by mutableStateOf<ModelState>(ModelState.Missing())
        private set
    var making by mutableStateOf<Making?>(null)
        private set
    var tools by mutableStateOf(shelf.read().map { saved ->
        val run = saved.run?.onBoot(boot)
        if (run == saved.run) saved else saved.copy(run = run)
    })
        private set
    private var timerSteps by mutableStateOf<Map<String, Int>>(emptyMap())
        private set
    var highlight by mutableStateOf<Highlight?>(null)
        private set
    var readyLine by mutableStateOf<ReadyLine?>(null)
        private set
    var taps = Taps()
        private set
    var selected by mutableStateOf<String?>(null)
        private set
    private var draft by mutableStateOf("")
    var homeWords: String
        get() = draft
        set(value) {
            if (draft == value) return
            draft = value
            if (making != null || selected != null) return
            val wish = value.trim()
            if (wish.isEmpty()) runs = 0
            main.removeCallbacks(pause)
            if (preview?.first == wish) return
            if (preview != null) {
                cancelAhead()
                prepare(null)
            }
            if (modelState == ModelState.Ready && runs < PAUSES_MS.size && wish.any { it.isWhitespace() }) main.postDelayed(pause, PAUSES_MS[runs])
        }
    var changeWords by mutableStateOf("")
    var today by mutableStateOf(LocalDate.now())
    var message by mutableStateOf<String?>(null)
        private set

    val keepsScreenOn get() = making != null || modelState is ModelState.Downloading || tools.any { it.run?.startedAt != null }
    val current get() = tools.firstOrNull { it.id == selected }

    init {
        // Give older counts a day once, even if the app restarts before the next count.
        fun undated(saved: Saved) = saved.kind == Kind.COUNTER && saved.counts.isNotEmpty() && saved.countDay == null
        if (tools.any(::undated)) save(tools.map { if (undated(it)) it.copy(countDay = today) else it })
    }

    fun startModel() {
        if (modelState == ModelState.Missing() && model.present) openModel()
    }

    fun getModel() {
        if (modelState == ModelState.Ready || modelState == ModelState.Opening || transfer != null) return
        if ((modelState as? ModelState.Failed)?.retry == false) return
        if (message == DOWNLOAD_FIRST) message = null
        if (model.present) {
            openModel()
            return
        }
        val work = Work()
        transfer = work
        modelState = ModelState.Downloading(0)
        worker.execute {
            val result = runCatching {
                model.download({ work.cancelled }) { bytes ->
                    main.post { if (transfer === work && !work.cancelled) modelState = ModelState.Downloading(bytes) }
                }
            }
            main.post {
                if (transfer !== work) return@post
                transfer = null
                if (work.cancelled) {
                    if (model.present) openModel() else modelState = ModelState.Missing()
                } else result.fold({ openModel() }, { failure ->
                    restoreWords()
                    modelState = ModelState.Failed((failure as? ModelFile.Problem)?.message ?: "The model download could not finish.")
                })
            }
        }
    }

    fun cancelDownload() {
        val work = transfer ?: return
        work.cancelled = true
        restoreWords()
        modelState = ModelState.Stopping
    }

    private fun openModel() {
        modelState = ModelState.Opening
        val begin = SystemClock.elapsedRealtime()
        val tooLong = Runnable { if (modelState == ModelState.Opening) modelStuck(Maker.Stuck()) }
        main.postDelayed(tooLong, LONGEST_MS)
        worker.execute {
            val result = runCatching {
                // What the engine keeps for the next start belongs to one version of LiteRT-LM.
                val cache = File(app.cacheDir, "litertlm-${BuildConfig.LITERTLM}")
                app.cacheDir.listFiles { old -> old.name.startsWith("litertlm-") && old != cache }?.forEach { it.deleteRecursively() }
                Maker(model.file, cache, Forms(app.assets.open("forms.json").bufferedReader().use { it.readText() }))
            }
            main.removeCallbacks(tooLong)
            result.fold({
                main.post {
                    maker = it
                    modelState = ModelState.Ready
                    Log.i(TAG, "The model opened in ${SystemClock.elapsedRealtime() - begin} ms")
                    if (making != null) start() else focused?.let { (_, kind) -> prepare(kind) }
                }
            }, {
                Log.e(TAG, "The model could not open.", it)
                main.post { restoreWords() }
                val damaged = runCatching { !model.matchesChecksum() && model.file.delete() }
                    .onFailure { Log.e(TAG, "The model checksum could not be checked.", it) }.getOrDefault(false)
                main.post {
                    restoreWords()
                    modelState = if (damaged) ModelState.Missing("The model file was damaged. Please download it again.")
                    else ModelState.Failed("The model could not open on this phone.")
                }
            })
        }
    }

    fun focus(kind: Kind?) {
        focused = selected to kind
        if (making == null && preview == null && modelState == ModelState.Ready) prepare(kind)
    }

    private fun prepare(kind: Kind?) {
        val active = maker ?: return
        worker.execute {
            if (maker !== active) return@execute
            runCatching { active.prepare(kind) }.onFailure {
                if (it is Maker.Stuck) modelStuck(it) else Log.e(TAG, "The model could not prepare.", it)
            }
        }
    }

    private fun canRunAhead(): Boolean {
        val power = app.getSystemService(PowerManager::class.java) ?: return false
        return !power.isPowerSaveMode && power.currentThermalStatus < PowerManager.THERMAL_STATUS_MODERATE
    }

    private fun ahead() {
        val active = maker ?: return
        if (selected != null || making != null || modelState != ModelState.Ready || !canRunAhead()) return
        val wish = draft.trim()
        val work = Work()
        preview = wish to work
        runs++
        worker.execute {
            if (maker !== active || work.cancelled) return@execute
            val result = work.perform(active) {
                if (!canRunAhead()) return@perform false
                active.ahead(wish, { work.cancelled }) { kind ->
                    main.post {
                        if (preview?.second !== work) return@post
                        work.kind = kind
                        making = making?.let { if (it.id == null && it.kind == null && it.words == wish) it.copy(kind = kind) else it }
                    }
                }
                true
            } ?: return@execute
            val failure = result.exceptionOrNull()
            if (failure is Maker.Stuck) modelStuck(failure)
            else if (failure != null && failure !is Maker.Stopped) Log.e(TAG, "Could not work ahead.", failure)
            if (result.getOrNull() != true) main.post {
                if (preview?.second === work) preview = null
            }
        }
    }

    private fun cancelAhead() {
        main.removeCallbacks(pause)
        preview?.second?.cancel()
        preview = null
    }

    fun send(words: String) {
        if (making != null || words.isBlank()) return
        when (val state = modelState) {
            is ModelState.Missing, is ModelState.Failed -> {
                if (state !is ModelState.Failed || state.retry) message = DOWNLOAD_FIRST
                return
            }
            ModelState.Stopping -> return
            is ModelState.Downloading, ModelState.Opening, ModelState.Ready -> Unit
        }
        val saved = current
        val wish = words.trim()
        if (saved == null && preview?.first == wish) main.removeCallbacks(pause) else cancelAhead()
        runs = 0
        message = null
        if (saved == null) draft = "" else changeWords = ""
        readyLine = null
        highlight = null
        making = Making(wish, saved?.id, 0L, saved?.kind ?: preview?.second?.kind)
        if (modelState == ModelState.Ready) start()
    }

    private fun start() {
        val active = maker ?: return
        val asking = making ?: return
        val old = current
        val work = Work()
        job = work
        making = asking.copy(since = SystemClock.elapsedRealtime())
        main.postDelayed({ if (job === work) modelStuck(Maker.Stuck()) }, LONGEST_MS)
        worker.execute {
            if (work.cancelled || maker !== active) return@execute
            var kind = asking.kind
            val onText = { words: String -> partial(work, kind, words) }
            val answer = work.perform(active) {
                if (old == null) active.make(asking.words, { work.cancelled }, { next ->
                    kind = next
                    main.post { if (job === work) making = making?.copy(kind = next) }
                }, onText) else active.change(old.kind, old.jsonForChange(), asking.words, { work.cancelled }, onText)
            } ?: return@execute
            val failure = answer.exceptionOrNull()
            if (failure is Maker.Stuck) {
                modelStuck(failure)
                return@execute
            }
            val valid = answer.getOrNull()?.takeIf {
                (old == null || old.kind == it.kind) && runCatching { Tool.finished(it.kind, it.json) }.isSuccess
            }
            main.post {
                if (job !== work) return@post
                job = null
                preview = null
                if (valid != null) {
                    making = null
                    finish(asking, valid, old?.numbers.orEmpty())
                } else {
                    restoreWords()
                    message = failure?.message?.lineSequence()?.firstOrNull()?.takeIf { it.isNotBlank() }
                        ?: if (asking.id == null) "That did not become a tool. Say it another way."
                        else "That change did not work. Say it another way."
                }
            }
        }
    }

    private fun partial(work: Work, kind: Kind?, words: String) {
        if (work.cancelled || kind == null) return
        val tool = Tool.soFar(kind, words) ?: return
        val stepsReady = tool is Tool.Timer && tool.steps.isNotEmpty() && hasSteps(words)
        main.post {
            if (job === work) making = making?.let {
                it.copy(kind = kind, tool = tool, stepsReady = it.stepsReady || stepsReady)
            }
        }
    }

    private fun modelStuck(failure: Maker.Stuck) {
        maker = null
        main.post {
            job = null
            cancelAhead()
            restoreWords()
            modelState = ModelState.Failed(failure.message.orEmpty(), retry = false)
        }
    }

    /** True when only a new start of the app helps. What is on the shelf is written first. */
    fun isLost(): Boolean {
        if ((modelState as? ModelState.Failed)?.retry != false) return false
        runCatching { writer.submit {}.get(2, TimeUnit.SECONDS) }
        return true
    }

    private fun hasSteps(words: String): Boolean {
        val text = words.trimEnd()
        return runCatching { JSONObject(text).has("steps") }.getOrDefault(false) ||
            runCatching { JSONObject(text.removeSuffix(",") + "}").has("steps") }.getOrDefault(false)
    }

    private fun finish(asking: Making, answer: Maker.Made, sent: Map<String, String>) {
        val old = current
        Log.i(TAG, "${answer.kind.word}: kind after ${answer.kindMs} ms, first letter after ${answer.firstMs} ms, finished after ${answer.doneMs} ms, ahead=${answer.ahead}, heldAgain=${answer.heldAgain}")
        if (old == null) {
            val saved = Saved.made(asking.words, answer)
            save(listOf(saved) + tools)
            open(saved.id)
            readyLine = ReadyLine.MADE
        } else {
            val now = SystemClock.elapsedRealtime()
            val saved = old.changed(answer.json, asking.words, now, sent)
            if (saved.tool is Tool.Total) taps.changed(saved.tool)
            update(saved)
            readyLine = ReadyLine.CHANGED
            val mark = Highlight(old.tool)
            highlight = mark
            main.postDelayed({ if (highlight === mark) highlight = null }, 2_000)
            if (saved.tool is Tool.Timer) {
                alarms.cancel(saved.id)
                cued.remove(saved.id)
                schedule(saved, now)
            }
        }
    }

    fun back() {
        if (making == null) {
            open(null)
            return
        }
        job?.cancel()
        job = null
        cancelAhead()
        restoreWords()
    }

    private fun restoreWords() {
        val asking = making ?: return
        making = null
        if (asking.id == null) draft = asking.words else changeWords = asking.words
    }

    fun open(id: String?) {
        if (making != null) return // a tap that came late: what is being made belongs to the screen it was asked on
        cancelAhead()
        selected = id
        readyLine = null
        taps = Taps()
        focused = null
        changeWords = ""
        highlight = null
        message = null
    }

    private fun update(saved: Saved) = save(tools.map { if (it.id == saved.id) saved else it })

    fun edit(shown: Saved, change: (Saved) -> Saved): Boolean {
        val latest = current?.takeIf { it.id == shown.id && it.json == shown.json } ?: return false
        update(change(latest))
        return true
    }

    fun count(shown: Saved, name: String, amount: Long) {
        today = LocalDate.now()
        edit(shown) { it.counted(name, amount, today) }
    }

    fun resetCounts(shown: Saved) {
        edit(shown) { it.copy(counts = emptyMap(), countDay = null) }
    }

    fun remove(id: String) {
        alarms.cancel(id)
        cued.remove(id)
        timerSteps = timerSteps - id
        save(tools.filterNot { it.id == id })
    }

    private fun save(list: List<Saved>) {
        val version = ++shelfVersion
        tools = list
        writer.execute {
            if (version == shelfVersion) try {
                shelf.write(list)
            } catch (failure: Exception) {
                Log.e(TAG, "The shelf could not be saved.", failure)
                main.post { message = "The shelf could not be saved." }
            }
        }
    }

    fun switchTimer(saved: Saved) {
        if (current !== saved) return
        val now = SystemClock.elapsedRealtime()
        val timer = saved.tool as Tool.Timer
        val run = saved.run ?: TimerRun()
        val spent = run.elapsed(now)
        val next = when {
            timer.place(spent).done -> {
                if (run.startedAt != null) signal(true)
                TimerRun(startedAt = now, boot = boot)
            }
            run.startedAt != null -> TimerRun(spent = spent, boot = boot)
            else -> TimerRun(startedAt = now, spent = spent, boot = boot)
        }
        setRun(saved, next, now)
    }

    fun resetTimer(id: String) {
        val saved = tools.firstOrNull { it.id == id && it.tool is Tool.Timer } ?: return
        setRun(saved, TimerRun(boot = boot), SystemClock.elapsedRealtime())
    }

    fun timerStep(id: String) = timerSteps[id]

    fun resumeTimers() {
        val now = SystemClock.elapsedRealtime()
        tools.forEach { saved ->
            val start = saved.run?.startedAt
            val at = alarms.dueAt(saved.id)
            if (start != null && at != null && at <= now) timerCue(saved.id, at, start)
            else if (at == null) schedule(saved, now, restoring = true)
        }
    }

    private fun setRun(saved: Saved, run: TimerRun, now: Long) {
        alarms.cancel(saved.id)
        cued.remove(saved.id)
        val next = saved.copy(run = run)
        update(next)
        schedule(next, now)
    }

    private fun schedule(saved: Saved, now: Long, restoring: Boolean = false) {
        val timer = saved.tool as? Tool.Timer ?: return
        val run = saved.run
        if (run == null) {
            timerSteps = timerSteps - saved.id
            return
        }
        val place = timer.place(run.elapsed(now))
        timerSteps = timerSteps + (saved.id to place.step)
        val start = run.startedAt ?: return
        if (place.done) {
            setRun(saved, TimerRun(spent = timer.wholeMs, boot = boot), now)
            signal(true)
        } else alarms.set(saved.id, now + place.leftMs, start, restoring)
    }

    private fun timerCue(id: String, at: Long, start: Long): Long {
        val saved = tools.firstOrNull { it.id == id } ?: return 0
        val run = saved.run?.takeIf { it.startedAt == start } ?: return 0
        val now = SystemClock.elapsedRealtime()
        if (at > now || at <= start || at <= (cued[id] ?: start)) return 0
        val timer = saved.tool as Tool.Timer
        val elapsed = run.elapsed(now)
        val place = timer.place(elapsed)
        if (place.done) {
            setRun(saved, TimerRun(spent = timer.wholeMs, boot = boot), now)
            return signal(true)
        }
        val lateness = place.lengthMs - place.leftMs
        val boundary = now - lateness
        if (boundary < at) return 0
        cued[id] = boundary
        schedule(saved, now)
        return if (lateness <= 1_500) signal(false) else 0
    }

    fun timerBroadcast(id: String, at: Long, start: Long, finish: () -> Unit) {
        val duration = timerCue(id, at, start)
        val until = SystemClock.elapsedRealtime() + duration
        writer.execute {
            main.postDelayed(finish, (until - SystemClock.elapsedRealtime()).coerceAtLeast(0))
        }
    }

    private fun signal(done: Boolean): Long {
        Log.i(TAG, "cue: done=$done")
        val duration = if (done) 420 else 100
        runCatching {
            val alarm = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).build()
            @Suppress("DEPRECATION")
            app.getSystemService(VibratorManager::class.java).defaultVibrator
                .vibrate(VibrationEffect.createOneShot(duration.toLong(), VibrationEffect.DEFAULT_AMPLITUDE), alarm)
        }
        runCatching {
            val sound = tone ?: ToneGenerator(AudioManager.STREAM_ALARM, 70).also { tone = it }
            sound.startTone(ToneGenerator.TONE_DTMF_9, duration)
        }
        return duration.toLong()
    }
}

