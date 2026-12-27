package io.github.johnrocky.whosaidwhat

import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.drawable.GradientDrawable
import android.media.AudioManager
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.text.InputType
import android.text.SpannableString
import android.text.Spanned
import android.text.format.DateUtils
import android.text.style.BackgroundColorSpan
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.AbsListView
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import io.github.johnrocky.whosaidwhat.people.Activity
import java.io.File
import java.io.IOException
import java.util.concurrent.CancellationException
import kotlin.concurrent.thread

class MainActivity : ComponentActivity(), Work.Listener {
    private class Input(val uri: Uri, val go: Boolean = false, val test: Boolean = false, val example: File? = null)

    private companion object {
        var cleanedExamples = false
    }

    private val store by lazy { Store(File(filesDir, "transcripts")) }
    private val home by lazy { findViewById<View>(R.id.home) }
    private val page by lazy { findViewById<View>(R.id.page) }
    private val note by lazy { findViewById<TextView>(R.id.note) }
    private val recording by lazy { findViewById<RecordingView>(R.id.recording) }
    private val splitButton by lazy { findViewById<View>(R.id.split) }
    private val list by lazy { findViewById<ListView>(R.id.turns) }
    private val nothing by lazy { findViewById<TextView>(R.id.nothing) }
    private val state by lazy { findViewById<TextView>(R.id.state) }
    private val playButton by lazy { findViewById<ImageButton>(R.id.play) }

    private var past = emptyList<Transcript>()
    private var waiting: Input? = null // chosen before the models were ready, or while another one waited for its tap
    private var ready = false
    private var preparing = false
    private var work: Work? = null
    private var input: Input? = null
    private var started = false
    private var stopping = false
    private var dialog: AlertDialog? = null

    // What the page shows. [open] stays null while the words are still being written.
    private var open: Transcript? = null
    private var words = emptyList<Word>()
    private var names = emptyMap<Int, String>()
    private var turns = emptyList<Turn>()
    private var pieces = emptyList<VoicePiece>()
    private var only: Int? = null
    private var now = -1 // the word being heard
    private var player: Player? = null
    private var sound: Sound? = null
    private var wave: Waveform? = null
    private var waveThread: Thread? = null
    private var rowThread: Thread? = null
    private var touched = 0L

    /** The earphones were pulled out: the phone's own speaker must not go on with it. */
    private val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = pause()
    }

    private val choose = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> if (uri != null) start(Input(uri)) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        findViewById<View>(R.id.open).setOnClickListener { choose.launch(arrayOf("audio/*", "video/*")) }
        findViewById<View>(R.id.example).setOnClickListener { example() }
        findViewById<View>(R.id.back).setOnClickListener { onBackPressedDispatcher.onBackPressed() }
        findViewById<View>(R.id.share).setOnClickListener { share() }
        findViewById<View>(R.id.stop).setOnClickListener { askToStop() }
        splitButton.setOnClickListener {
            started = true
            buttons()
            work?.go()
        }
        playButton.setOnClickListener { if (player?.playing == true) pause() else playFrom(recording.position) }
        recording.onChoose = ::choosePerson
        recording.onSeek = ::seek
        list.adapter = lines
        list.emptyView = nothing
        list.setOnTouchListener { _, event -> if (event.action != MotionEvent.ACTION_UP) touched = System.currentTimeMillis(); false }
        findViewById<ListView>(R.id.past).apply {
            adapter = pastRows
            setOnItemClickListener { _, _, i, _ -> show(past[i]) }
            setOnItemLongClickListener { _, _, i, _ -> askToDelete(past[i]); true }
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    work != null -> if (started) askToStop() else stopWork()
                    page.visibility == View.VISIBLE -> goHome()
                    else -> finish()
                }
            }
        })
        if (store.clean()) tell("The last recording was not written down to its end. Open it again.")
        if (!cleanedExamples) {
            cacheDir.listFiles { file -> file.isFile && file.name.startsWith("example-") }?.forEach { it.delete() }
            cleanedExamples = true
        }
        shared().deleteRecursively()
        goHome()
        prepare()
        // Opened again from the list of recent apps, it still carries the recording of last time.
        if (savedInstanceState == null && intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY == 0) take(intent)
    }

    override fun onStart() {
        super.onStart()
        ContextCompat.registerReceiver(this, unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY), ContextCompat.RECEIVER_NOT_EXPORTED)
    }

    override fun onStop() {
        unregisterReceiver(unplugged)
        pause()
        super.onStop()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        take(intent)
    }

    override fun onDestroy() {
        dismissDialog()
        work?.stop()
        waiting?.example?.delete()
        closeSound()
        super.onDestroy()
    }

    /** The first start copies the model files out of the app. If that fails, the next recording tries again. */
    private fun prepare() {
        ready = Models.ready(this)
        if (ready || preparing) return
        preparing = true
        note.text = getString(R.string.preparing, 0)
        thread(name = "models") {
            var last = -1
            val problem = runCatching {
                Models.unpack(this) { part ->
                    val percent = (part * 100).toInt()
                    if (percent != last) runOnUiThread { note.text = getString(R.string.preparing, percent) }
                    last = percent
                }
            }.exceptionOrNull()
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                preparing = false
                ready = problem == null
                note.text = if (problem == null) getString(R.string.privacy) else if (Work.isFull(problem)) Work.NO_SPACE else problem.message
                waiting?.let { waiting = null; if (ready) start(it) else it.example?.delete() }
            }
        }
    }

    /** A recording shared from another app, or, for tests, a file of our own named in the call. */
    private fun take(intent: Intent) {
        when (intent.action) {
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)?.let { start(Input(it)) }
            Intent.ACTION_VIEW -> intent.data?.let { start(Input(it)) }
            else -> intent.getStringExtra("file")?.let {
                val uri = Uri.fromFile(File(filesDir, "inputs/${File(it).name}"))
                start(Input(uri, go = intent.getBooleanExtra("go", false), test = true))
            }
        }
    }

    private fun start(input: Input) {
        if (work != null && started && !stopping) {
            input.example?.delete()
            return tell("One recording at a time. Open it again when this one is written down.")
        }
        dismissDialog()
        if (work != null || !ready) {
            waiting?.example?.delete()
            waiting = input
            // Nothing of the one on the page is written yet: the new one takes its place as soon as it has let go.
            return if (work != null) stopWork() else prepare()
        }
        closeSound()
        this.input = input
        started = input.go
        open = null
        words = emptyList()
        names = emptyMap()
        pieces = emptyList()
        only = null
        val title = if (input.example != null) "Open day planning" else nameOf(input.uri)
        turnPage(title)
        recording.show(0f)
        recording.visibility = View.GONE
        refresh()
        work = Work(applicationContext, input.uri, title, store, this)
        state.text = ""
        if (started) work?.go()
        buttons()
    }

    /** Half a minute of a made-up meeting, for somebody who has no recording at hand. */
    private fun example() = saving {
        val file = File.createTempFile("example-", ".m4a", cacheDir)
        try {
            assets.open("example.m4a").use { from -> file.outputStream().use { from.copyTo(it) } }
        } catch (e: IOException) {
            file.delete()
            throw e
        }
        start(Input(Uri.fromFile(file), example = file))
    }

    private fun saving(what: () -> Unit) = try {
        what()
    } catch (e: IOException) {
        tell(if (Work.isFull(e)) Work.NO_SPACE else "This could not be saved.")
    }

    private fun tell(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    private fun showDialog(next: AlertDialog) {
        dismissDialog()
        dialog = next
        next.setOnDismissListener { if (dialog === next) dialog = null }
        next.show()
    }

    private fun dismissDialog() {
        val shown = dialog
        dialog = null
        shown?.dismiss()
    }

    private fun nameOf(uri: Uri): String {
        val name = if (uri.scheme == "file") uri.lastPathSegment else runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { if (it.moveToFirst()) it.getString(0) else null }
        }.getOrNull() // some apps that share a file do not answer this
        return name?.substringBeforeLast('.')?.ifBlank { null } ?: "Recording"
    }

    // ---- while the work goes on

    override fun onStep(step: Work.Step, part: Float) {
        val percent = "${(part * 100).toInt()}%"
        if (step == Work.Step.PEOPLE) recording.listened = part
        state.text = when (step) {
            Work.Step.SOUND -> "Opening the sound… $percent"
            Work.Step.PEOPLE -> "Who speaks when…" + if ((work?.seconds ?: 0f) > 60) " $percent" else "" // the wave itself shows it; for a minute of sound the number would only flicker
            Work.Step.WORDS -> "Writing the words… $percent"
        } + if ((work?.seconds ?: 0f) > 120) "\nKeep the app open" else ""
    }

    override fun onSound(sound: Sound, wave: Waveform) {
        input?.example?.delete()
        this.sound = sound
        this.wave = wave
        recording.show(sound.seconds, wave.bars)
        recording.visibility = View.VISIBLE
        buttons()
    }

    override fun onPeople(pieces: List<VoicePiece>, bars: Map<Int, FloatArray>) {
        showPieces(pieces, animate = true, bars = bars)
    }

    override fun onWords(words: List<Word>) {
        this.words = words
        refresh()
    }

    override fun onDone(transcript: Transcript) {
        val times = work?.times
        work = null
        dismissDialog()
        open = transcript
        words = transcript.words
        if (pieces != transcript.voicePieces) showPieces(transcript.voicePieces)
        refresh()
        buttons()
        if (player?.playing != true) list.setSelection(0) // the last lines were in sight while it wrote; reading begins at the first
        if (input?.test == true) record(transcript, times.orEmpty())
        input = null
    }

    override fun onStopped(problem: String?) {
        work = null
        stopping = false
        val input = input
        this.input = null
        input?.example?.delete()
        if (isDestroyed) return
        goHome()
        waiting?.let { waiting = null; return start(it) }
        if (problem != null && input?.test == true) File(filesDir, "runs").apply { mkdirs() }.resolve("stopped.txt").writeText(problem)
        if (problem != null) showDialog(AlertDialog.Builder(this).setTitle("This recording could not be written down")
            .setMessage(problem).setPositiveButton("OK", null).create())
    }

    private fun askToStop() {
        val running = work ?: return
        val t = open
        if (stopping) return
        showDialog(AlertDialog.Builder(this).setTitle("Stop writing?").setMessage("What is written so far will be lost.")
            .setPositiveButton(R.string.stop) { shown, _ ->
                if (dialog === shown && work === running && open === t) stopWork()
            }.setNegativeButton("Go on", null).create())
    }

    private fun stopWork() {
        val running = work ?: return
        dismissDialog()
        stopping = true
        pause()
        running.stop()
    }

    /** For tests: what a run gave and how long its parts took. */
    private fun record(t: Transcript, times: Map<String, Float>) {
        val folder = File(filesDir, "runs").apply { mkdirs() }
        File(folder, "${t.id}.txt").writeText(times.entries.joinToString("\n", postfix = "\n") { "${it.key} ${it.value}" } + "seconds ${t.seconds}\n")
        store.soundOf(t.id).resolveSibling("${t.id}.json").copyTo(File(folder, "${t.id}.json"), overwrite = true)
    }

    // ---- the page

    private fun show(t: Transcript) {
        dismissDialog()
        if (work != null) return
        val sound = runCatching { Sound(store.soundOf(t.id)) }.getOrNull()
            ?: return tell("The sound of this recording cannot be read.")
        waiting?.example?.delete()
        waiting = null
        closeSound()
        open = t
        words = t.words
        names = t.names
        only = null
        this.sound = sound
        turnPage(t.title)
        recording.show(sound.seconds)
        recording.visibility = View.VISIBLE
        showPieces(t.voicePieces)
        refresh()
        buttons()
        list.setSelection(0)
        waveThread = thread(name = "Wave") {
            val result = try {
                sound.waveform { Thread.currentThread().isInterrupted }
            } catch (_: CancellationException) {
                return@thread
            } catch (_: IOException) {
                null
            }
            runOnUiThread {
                if (this.sound !== sound) return@runOnUiThread
                if (result == null) {
                    goHome()
                    tell("The sound of this recording cannot be read.")
                } else {
                    wave = result
                    recording.showWave(result.bars)
                    drawRows()
                }
            }
        }
    }

    private fun turnPage(title: String) {
        findViewById<TextView>(R.id.heading).text = title
        home.visibility = View.GONE
        page.visibility = View.VISIBLE
    }

    private fun goHome() {
        dismissDialog()
        closeSound()
        open = null
        past = store.all()
        findViewById<View>(R.id.example).visibility = if (past.isEmpty()) View.VISIBLE else View.GONE
        pastRows.notifyDataSetChanged()
        page.visibility = View.GONE
        home.visibility = View.VISIBLE
        buttons()
    }

    /** Words, names or the chosen person changed. */
    private fun refresh() {
        val before = turns.firstOrNull { now in it.first..it.last }?.first
        val all = turnsOf(words)
        turns = if (only == null) all else all.filter { it.who == only }
        val playing = player?.playing == true
        if (playing) now = wordAt(recording.position)
        scrollMode()
        nothing.text = when {
            open == null -> ""
            only != null -> getString(R.string.nothing_for_person)
            else -> getString(R.string.nothing)
        }
        lines.notifyDataSetChanged()
        labelMarks()
        if (playing) {
            val turn = turns.indexOfFirst { now in it.first..it.last }
            if (turns.getOrNull(turn)?.first != before) follow(turn)
        }
    }

    private fun showPieces(pieces: List<VoicePiece>, animate: Boolean = false, bars: Map<Int, FloatArray>? = null) {
        this.pieces = pieces
        recording.showPieces(pieces, animate)
        labelMarks()
        if (bars == null) drawRows() else recording.showBars(bars) // until the new rows are drawn, the old ones stay
    }

    private fun drawRows() {
        rowThread?.interrupt()
        val sound = sound ?: return
        val wave = wave ?: return
        val pieces = pieces
        if (pieces.isEmpty()) return
        rowThread = thread(name = "Voice rows") {
            val bars = try {
                sound.waveRows(wave, pieces) { Thread.currentThread().isInterrupted }
            } catch (_: IOException) {
                return@thread
            } catch (_: CancellationException) {
                return@thread
            }
            runOnUiThread { if (this.sound === sound && this.pieces === pieces) recording.showBars(bars) }
        }
    }

    private fun labelMarks() {
        val spoken = pieces.groupBy { it.who }.mapValues { (_, spans) -> spans.sumOf { (it.end - it.start).toDouble() } }
        recording.labelMarks(only, names, spoken)
    }

    /** One person alone: only their lines, and only their voice when it plays. */
    private fun choosePerson(who: Int?) {
        selectPerson(who)
        if (player?.playing == true) playFrom(if (who == null) recording.position else pieces.first { it.who == who }.start)
    }

    private fun selectPerson(who: Int?) {
        only = who
        refresh()
        list.setSelection(0)
    }

    private fun name(who: Int) = names[who] ?: "Speaker ${who + 1}"

    private fun buttons() {
        val working = work != null && (started || sound == null)
        splitButton.visibility = if (work != null && !working) View.VISIBLE else View.GONE
        findViewById<View>(R.id.stop).visibility = if (working) View.VISIBLE else View.GONE
        findViewById<View>(R.id.stop).isEnabled = !stopping
        splitButton.isEnabled = !stopping
        findViewById<View>(R.id.share).visibility = if (open == null) View.INVISIBLE else View.VISIBLE
        val playing = player?.playing == true
        playButton.visibility = if (sound == null) View.GONE else View.VISIBLE
        playButton.isEnabled = !stopping
        playButton.setImageResource(if (playing) R.drawable.ic_pause else R.drawable.ic_play)
        playButton.contentDescription = getString(if (playing) R.string.pause else R.string.play)
        if (working || playing) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (!working) showTime()
        scrollMode()
    }

    private fun showTime() {
        state.text = clock(recording.position) + " / " + clock(recording.seconds)
    }

    private fun scrollMode() {
        list.transcriptMode = if (work != null && player?.playing != true) AbsListView.TRANSCRIPT_MODE_ALWAYS_SCROLL
        else AbsListView.TRANSCRIPT_MODE_DISABLED
    }

    private fun closeSound() {
        player?.close()
        player = null
        waveThread?.interrupt()
        waveThread = null
        rowThread?.interrupt()
        rowThread = null
        wave = null
        sound?.close()
        sound = null
        now = -1
    }

    // ---- playing

    private fun seek(who: Int?, at: Float) {
        if (stopping) return
        if (who != only) selectPerson(who)
        val from = if (who == null) at else {
            val spans = pieces.filter { it.who == who }
            val next = spans.firstOrNull { it.end > at } ?: spans.firstOrNull() ?: return
            if (at < next.end) maxOf(at, next.start) else next.start
        }
        playFrom(from)
    }

    private fun playFrom(from: Float) {
        if (stopping) return
        val sound = sound ?: return
        val ranges = when {
            only == null -> null
            open != null && open?.pieces == null -> turns.map { maxOf(0f, words[it.first].start - 0.35f)..words[it.last].end + 0.1f }
            else -> pieces.filter { it.who == only }.map { it.start..it.end }
        }
        val player = player ?: Player(sound, ::heard, ::ended).also { player = it }
        player.play(from, ranges)
        touched = 0
        heard(player.position, seeking = true)
        buttons()
    }

    private fun pause() {
        player?.let {
            val playing = it.playing
            it.pause()
            if (playing) heard(it.position)
        }
        buttons()
    }

    private fun ended(finished: Boolean) {
        if (finished) {
            now = -1
            recording.position = 0f
            lines.notifyDataSetChanged()
        }
        buttons()
    }

    private fun heard(at: Float, seeking: Boolean = false) {
        recording.position = at
        if (work == null || !started) showTime()
        val word = wordAt(at)
        if (word == now && !seeking) return
        val before = turns.indexOfFirst { now in it.first..it.last }
        now = word
        val turn = turns.indexOfFirst { now in it.first..it.last }
        for (i in setOf(before, turn)) if (i >= 0) list.getChildAt(i - list.firstVisiblePosition)?.let { lines.getView(i, it, list) }
        if (turn != before || seeking) follow(turn)
    }

    private fun wordAt(at: Float): Int = words.indexOfLast { (only == null || it.who == only) && it.start - 0.3f <= at }
        .let { if (it >= 0 && at > words[it].end + 1f) -1 else it }

    private fun follow(turn: Int) {
        if (turn >= 0 && System.currentTimeMillis() - touched > 4000) {
            list.smoothScrollToPositionFromTop(turn, dp(90).toInt(), 300)
        }
    }

    // ---- corrections

    /** Gives a person a name. Two people with the same name become one: the model sometimes hears one person as two. */
    private fun rename(who: Int) {
        val t = open ?: return
        val field = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS
            setText(t.names[who] ?: "")
            hint = "Name"
            setSelection(text.length)
        }
        val frame = LinearLayout(this).apply { setPadding(dp(22).toInt(), dp(8).toInt(), dp(22).toInt(), 0); addView(field, LinearLayout.LayoutParams(-1, -2)) }
        val next = AlertDialog.Builder(this).setTitle("Who is ${name(who)}?").setView(frame)
            .setPositiveButton(R.string.save) { shown, _ ->
                if (dialog === shown && open === t) rename(t, who, field.text.toString().trim())
            }.setNegativeButton(R.string.cancel, null).create()
        next.window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        showDialog(next)
        field.requestFocus()
    }

    private fun rename(t: Transcript, who: Int, typed: String) {
        val same = t.names.entries.firstOrNull { it.key != who && it.value.equals(typed, ignoreCase = true) }?.key
        val words = if (same == null) t.words else t.words.map { if (it.who == who) it.copy(who = same) else it }
        val pieces = if (same == null || t.pieces == null) t.pieces
            else t.voicePieces.map { if (it.who == who) it.copy(who = same) else it }
        val names = if (typed.isEmpty() || same != null) t.names - who else t.names + (who to typed)
        keep(t, words, names, pieces)
    }

    /** Gives one line to somebody else. */
    private fun giveLine(turn: Turn) {
        val t = open ?: return
        val known = t.voicePieces.map { it.who }.distinct().sorted()
        val free = (0 until Activity.MAX_PEOPLE).firstOrNull { it !in known }
        val choices = known + listOfNotNull(free)
        showDialog(AlertDialog.Builder(this).setTitle("Who said this?")
            .setItems(choices.map { if (it == free) "Somebody else" else name(it) }.toTypedArray()) { shown, i ->
                if (dialog !== shown || open !== t) return@setItems
                val who = choices[i]
                if (who != turn.who) {
                    val pieces = moveVoice(t.voicePieces, t.words, turn, who, t.seconds)
                    val words = t.words.mapIndexed { i, w -> if (i in turn.first..turn.last) w.copy(who = who) else w }
                    keep(t, words, if (who == free) t.names - who else t.names, pieces)
                }
            }.create())
    }

    private fun keep(t: Transcript, words: List<Word>, names: Map<Int, String>, pieces: List<VoicePiece>?) = saving {
        if (open !== t) return@saving
        val changed = Transcript(t.id, t.title, t.made, t.seconds, words, names, pieces)
        store.save(changed)
        open = changed
        this.words = words
        this.names = names
        val voices = changed.voicePieces
        val wasOnly = only
        if (voices.none { it.who == only }) only = null
        if (this.pieces != voices) showPieces(voices)
        refresh()
        if (wasOnly != null) player?.takeIf { it.playing }?.let { playFrom(it.position) }
    }

    private fun share() = saving {
        val t = open ?: return@saving
        val text = t.asText()
        val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_SUBJECT, t.title)
        if (text.length < 100_000) send.putExtra(Intent.EXTRA_TEXT, text) else {
            // Android hands at most about 1 MB from one app to another: the text of a long recording goes as a file.
            val file = File(shared().apply { mkdirs() }, t.title.take(60).replace(Regex("[/\\\\:*?\"<>|\\p{Cntrl}]"), "_") + ".txt")
            file.writeText(text)
            send.putExtra(Intent.EXTRA_STREAM, FileProvider.getUriForFile(this, "$packageName.share", file)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, null))
    }

    /** Copies of texts that were too long to hand over in one piece. */
    private fun shared() = File(cacheDir, "share")

    private fun askToDelete(t: Transcript) {
        showDialog(AlertDialog.Builder(this).setTitle("Delete “${t.title}”?").setMessage("The text and this app's copy of the sound go. Your own recording stays where it is.")
            .setPositiveButton(R.string.delete) { shown, _ ->
                if (dialog !== shown || open != null || past.none { it === t }) return@setPositiveButton
                stopWork()
                store.delete(t.id)
                shared().deleteRecursively()
                goHome()
            }.setNegativeButton(R.string.cancel, null).create())
    }

    // ---- lists

    private val lines = object : BaseAdapter() {
        override fun getCount() = turns.size
        override fun getItem(i: Int) = turns[i]
        override fun getItemId(i: Int) = turns[i].first.toLong()
        override fun isEnabled(i: Int) = false

        override fun getView(i: Int, old: View?, parent: ViewGroup): View {
            val view = old ?: layoutInflater.inflate(R.layout.turn, parent, false)
            val turn = turns[i]
            val color = colorOf(turn.who)
            view.findViewById<TextView>(R.id.face).apply {
                text = names[turn.who]?.let(::initial) ?: "${turn.who + 1}"
                background = GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(color) }
                contentDescription = "Change who said this"
                setOnClickListener { giveLine(turn) }
            }
            view.findViewById<TextView>(R.id.name).apply { text = name(turn.who); setTextColor(color); setOnClickListener { rename(turn.who) } }
            view.findViewById<TextView>(R.id.time).text = clock(words[turn.first].start)
            val starts = IntArray(turn.last - turn.first + 1)
            for (w in turn.first until turn.last) starts[w + 1 - turn.first] = starts[w - turn.first] + words[w].text.length + 1
            val text = SpannableString(said(words, turn))
            if (now in turn.first..turn.last) {
                val from = starts[now - turn.first]
                text.setSpan(BackgroundColorSpan(color and 0xFFFFFF or 0x38000000), from, from + words[now].text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
            view.findViewById<TextView>(R.id.text).apply {
                setText(text)
                setOnTouchListener { v, event ->
                    if (event.action == MotionEvent.ACTION_UP && open != null) {
                        v.performClick()
                        val at = getOffsetForPosition(event.x, event.y)
                        playFrom(maxOf(0f, words[turn.first + maxOf(0, starts.indexOfLast { it <= at })].start - 0.3f))
                    }
                    true
                }
            }
            return view
        }
    }

    private val pastRows = object : BaseAdapter() {
        override fun getCount() = past.size
        override fun getItem(i: Int) = past[i]
        override fun getItemId(i: Int) = i.toLong()

        override fun getView(i: Int, old: View?, parent: ViewGroup): View {
            val view = old ?: layoutInflater.inflate(R.layout.past, parent, false)
            val t = past[i]
            val count = t.voicePieces.map { it.who }.distinct().size
            view.findViewById<TextView>(R.id.title).text = t.title
            view.findViewById<TextView>(R.id.about).text =
                "$count ${if (count == 1) "person" else "people"} · ${clock(t.seconds)} · ${ago(t.made)}"
            return view
        }
    }

    private fun ago(made: Long): CharSequence = if (System.currentTimeMillis() - made < DateUtils.MINUTE_IN_MILLIS) "Just now" else DateUtils.getRelativeTimeSpanString(made)

    private fun clock(seconds: Float): String = DateUtils.formatElapsedTime(seconds.toLong()).removePrefix("0")

    private fun dp(n: Int) = n * resources.displayMetrics.density
}
