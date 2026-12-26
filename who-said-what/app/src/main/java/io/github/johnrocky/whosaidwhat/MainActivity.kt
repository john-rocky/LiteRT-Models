package io.github.johnrocky.whosaidwhat

import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Typeface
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
import android.view.Gravity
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
import io.github.johnrocky.whosaidwhat.people.Activity
import java.io.File
import java.io.IOException
import kotlin.concurrent.thread

class MainActivity : ComponentActivity(), Work.Listener {
    private val store by lazy { Store(File(filesDir, "transcripts")) }
    private val home by lazy { findViewById<View>(R.id.home) }
    private val page by lazy { findViewById<View>(R.id.page) }
    private val note by lazy { findViewById<TextView>(R.id.note) }
    private val band by lazy { findViewById<BandView>(R.id.band) }
    private val people by lazy { findViewById<LinearLayout>(R.id.people) }
    private val list by lazy { findViewById<ListView>(R.id.turns) }
    private val state by lazy { findViewById<TextView>(R.id.state) }
    private val playButton by lazy { findViewById<ImageButton>(R.id.play) }

    private var past = emptyList<Transcript>()
    private var waiting: Uri? = null // chosen before the models were ready
    private var ready = false
    private var preparing = false
    private var work: Work? = null
    private var stopQuestion: AlertDialog? = null

    // What the page shows. [open] stays null while the words are still being written.
    private var open: Transcript? = null
    private var words = emptyList<Word>()
    private var names = emptyMap<Int, String>()
    private var turns = emptyList<Turn>()
    private var only: Int? = null
    private var now = -1 // the word being heard
    private var player: Player? = null
    private var sound: Sound? = null
    private var touched = 0L

    /** The earphones were pulled out: the phone's own speaker must not go on with it. */
    private val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = pause()
    }

    private val choose = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> if (uri != null) start(uri) }

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        setContentView(R.layout.activity_main)
        findViewById<View>(R.id.open).setOnClickListener { choose.launch(arrayOf("audio/*", "video/*")) }
        findViewById<View>(R.id.example).setOnClickListener { example() }
        findViewById<View>(R.id.back).setOnClickListener { onBackPressedDispatcher.onBackPressed() }
        findViewById<View>(R.id.share).setOnClickListener { share() }
        findViewById<View>(R.id.stop).setOnClickListener { askToStop() }
        playButton.setOnClickListener { if (player?.playing == true) pause() else playFrom(if (band.position < 0) 0f else band.position) }
        band.onSeek = { if (open != null) playFrom(it) }
        list.adapter = lines
        list.emptyView = findViewById(R.id.nothing)
        list.setOnTouchListener { _, event -> if (event.action != MotionEvent.ACTION_UP) touched = System.currentTimeMillis(); false }
        findViewById<ListView>(R.id.past).apply {
            adapter = pastRows
            setOnItemClickListener { _, _, i, _ -> show(past[i]) }
            setOnItemLongClickListener { _, _, i, _ -> askToDelete(past[i]); true }
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() = when {
                work != null -> askToStop()
                page.visibility == View.VISIBLE -> goHome()
                else -> finish()
            }
        })
        if (store.clean()) tell("The last recording was not written down to its end. Open it again.")
        shared().deleteRecursively()
        goHome()
        prepare()
        // Opened again from the list of recent apps, it still carries the recording of last time.
        if (saved == null && intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY == 0) take(intent)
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
        work?.stop()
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
                waiting?.let { waiting = null; if (ready) start(it) }
            }
        }
    }

    /** A recording shared from another app, or, for tests, a file of our own named in the call. */
    private fun take(intent: Intent) {
        val uri = when (intent.action) {
            @Suppress("DEPRECATION") // its replacement needs Android 13
            Intent.ACTION_SEND -> intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
            Intent.ACTION_VIEW -> intent.data
            else -> intent.getStringExtra("file")?.let { Uri.fromFile(File(filesDir, "inputs/${File(it).name}")) }
        }
        intent.action = null
        if (uri != null) start(uri)
    }

    private fun start(uri: Uri) {
        if (work != null) return tell("One recording at a time. Open it again when this one is written down.")
        if (!ready) {
            waiting = uri
            return prepare()
        }
        closeSound()
        open = null
        words = emptyList()
        names = emptyMap()
        only = null
        turnPage(nameOf(uri))
        band.pieces = emptyList()
        band.position = -1f
        refresh()
        work = Work(applicationContext, uri, nameOf(uri), store, this)
        buttons()
    }

    /** Half a minute of a made-up meeting, for somebody who has no recording at hand. */
    private fun example() = saving {
        val file = File(cacheDir, "Open day planning.m4a")
        assets.open("example.m4a").use { from -> file.outputStream().use { from.copyTo(it) } }
        start(Uri.fromFile(file))
    }

    private fun saving(what: () -> Unit) = try {
        what()
    } catch (e: IOException) {
        tell(if (Work.isFull(e)) Work.NO_SPACE else "This could not be saved.")
    }

    private fun tell(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    private fun nameOf(uri: Uri): String {
        val name = if (uri.scheme == "file") uri.lastPathSegment else runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { if (it.moveToFirst()) it.getString(0) else null }
        }.getOrNull() // some apps that share a file do not answer this
        return name?.substringBeforeLast('.')?.ifBlank { null } ?: "Recording"
    }

    // ---- while the work goes on

    override fun onStep(step: Work.Step, part: Float) {
        val percent = "${(part * 100).toInt()}%"
        state.text = when (step) {
            Work.Step.SOUND -> "Opening the sound… $percent"
            Work.Step.PEOPLE -> "Telling the voices apart… $percent"
            Work.Step.WORDS -> "Writing… $percent"
        } + if ((work?.seconds ?: 0f) > 120) "\nKeep the app open" else ""
    }

    override fun onPeople(sound: Sound, activity: Activity) {
        band.seconds = sound.seconds
        band.pieces = activity.stretches().map { BandView.Piece(it[0] / 100f, it[1] / 100f, it[2]) }
    }

    override fun onWords(words: List<Word>) {
        this.words = words
        refresh()
    }

    override fun onDone(transcript: Transcript, sound: Sound) {
        val times = work?.times
        work = null
        stopQuestion?.dismiss()
        this.sound = sound
        show(transcript)
        if (intent.hasExtra("file")) record(transcript, times.orEmpty())
    }

    override fun onStopped(problem: String?) {
        work = null
        if (isDestroyed) return
        stopQuestion?.dismiss()
        goHome()
        if (problem != null && intent.hasExtra("file")) File(filesDir, "runs").apply { mkdirs() }.resolve("stopped.txt").writeText(problem)
        if (problem != null) AlertDialog.Builder(this).setTitle("This recording could not be written down").setMessage(problem).setPositiveButton("OK", null).show()
    }

    private fun askToStop() {
        stopQuestion = AlertDialog.Builder(this).setTitle("Stop writing?").setMessage("What is written so far will be lost.")
            .setPositiveButton(R.string.stop) { _, _ -> work?.stop() }.setNegativeButton("Go on", null).show()
    }

    /** For tests: what a run gave and how long its parts took. */
    private fun record(t: Transcript, times: Map<String, Float>) {
        val folder = File(filesDir, "runs").apply { mkdirs() }
        File(folder, "${t.id}.txt").writeText(times.entries.joinToString("\n", postfix = "\n") { "${it.key} ${it.value}" } + "seconds ${t.seconds}\n")
        store.soundOf(t.id).resolveSibling("${t.id}.json").copyTo(File(folder, "${t.id}.json"), overwrite = true)
    }

    // ---- the page

    private fun show(t: Transcript) {
        open = t
        words = t.words
        names = t.names
        only = null
        now = -1
        if (sound == null) sound = Sound(store.soundOf(t.id))
        turnPage(t.title)
        band.seconds = t.seconds
        band.position = 0f
        refresh()
        buttons()
        list.setSelection(0)
    }

    private fun turnPage(title: String) {
        findViewById<TextView>(R.id.heading).text = title
        home.visibility = View.GONE
        page.visibility = View.VISIBLE
    }

    private fun goHome() {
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
        val all = turnsOf(words)
        turns = if (only == null) all else all.filter { it.who == only }
        if (open != null) band.pieces = all.map { BandView.Piece(words[it.first].start, words[it.last].end, it.who) }
        band.only = only
        list.transcriptMode = if (open == null) AbsListView.TRANSCRIPT_MODE_ALWAYS_SCROLL else AbsListView.TRANSCRIPT_MODE_DISABLED
        findViewById<TextView>(R.id.nothing).text = if (open == null) "" else getString(R.string.nothing)
        lines.notifyDataSetChanged()
        val spoken = all.groupBy { it.who }.mapValues { (_, t) -> t.sumOf { (words[it.last].end - words[it.first].start).toDouble() } }
        val total = spoken.values.sum()
        people.visibility = if (all.isEmpty()) View.INVISIBLE else View.VISIBLE
        val chips = listOf<Triple<Int?, String, Int>>(Triple(null, getString(R.string.everyone), getColor(R.color.ink))) +
            spoken.toSortedMap().map { (who, s) -> Triple(who, "${Math.round(s / total * 100)}%", colorOf(who)) }
        while (people.childCount > chips.size) people.removeViewAt(people.childCount - 1)
        chips.forEachIndexed { i, (who, part, color) ->
            val chip = people.getChildAt(i) as TextView? ?: chip().also { people.addView(it) }
            val chosen = who == only
            chip.text = if (who == null) part else "${names[who] ?: who + 1}  $part"
            chip.contentDescription = if (who == null) part else "${name(who)}, $part"
            chip.setTextColor(if (chosen) getColor(R.color.card) else color)
            chip.background = GradientDrawable().apply {
                cornerRadius = dp(18)
                setColor(if (chosen) color else getColor(R.color.card))
                setStroke(dp(1).toInt(), if (chosen) color else getColor(R.color.line))
            }
            chip.setOnClickListener { if (open != null) choosePerson(who) }
        }
    }

    private fun chip() = TextView(this).apply {
        gravity = Gravity.CENTER
        textSize = 15f
        typeface = Typeface.DEFAULT_BOLD
        minHeight = dp(36).toInt()
        setPadding(dp(10).toInt(), 0, dp(10).toInt(), 0)
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(36).toInt()).apply { marginEnd = dp(6).toInt() }
    }

    /** One person alone: only their lines, and only their voice when it plays. */
    private fun choosePerson(who: Int?) {
        val playing = player?.playing == true
        only = who
        refresh()
        list.setSelection(0)
        if (who != null && playing) playFrom(words[turns.first().first].start) else if (playing) playFrom(band.position)
    }

    private fun name(who: Int) = names[who] ?: "Speaker ${who + 1}"

    private fun buttons() {
        val writing = work != null
        findViewById<View>(R.id.stop).visibility = if (writing) View.VISIBLE else View.GONE
        findViewById<View>(R.id.share).visibility = if (writing) View.INVISIBLE else View.VISIBLE
        val playing = player?.playing == true
        playButton.visibility = if (writing) View.GONE else View.VISIBLE
        playButton.setImageResource(if (playing) R.drawable.ic_pause else R.drawable.ic_play)
        playButton.contentDescription = getString(if (playing) R.string.pause else R.string.play)
        if (writing || playing) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (!writing) state.text = clock(maxOf(band.position, 0f)) + " / " + clock(band.seconds)
    }

    private fun closeSound() {
        player?.close()
        player = null
        sound?.close()
        sound = null
        now = -1
    }

    // ---- playing

    private fun playFrom(from: Float) {
        val sound = sound ?: return
        val pieces = if (only == null) null else turns.map { maxOf(0f, words[it.first].start - 0.35f)..words[it.last].end + 0.1f }
        val player = player ?: Player(sound, ::heard, ::ended).also { player = it }
        player.play(from, pieces)
        touched = 0
        buttons()
    }

    private fun pause() {
        player?.pause()
        buttons()
    }

    private fun ended() {
        now = -1
        band.position = 0f
        lines.notifyDataSetChanged()
        buttons()
    }

    private fun heard(at: Float) {
        band.position = at
        state.text = clock(at) + " / " + clock(band.seconds)
        val word = words.indexOfLast { it.start - 0.3f <= at }.let { if (it >= 0 && at > words[it].end + 1f) -1 else it }
        if (word == now) return
        val before = turns.indexOfFirst { now in it.first..it.last }
        now = word
        val turn = turns.indexOfFirst { now in it.first..it.last }
        for (i in setOf(before, turn)) if (i >= 0) list.getChildAt(i - list.firstVisiblePosition)?.let { lines.getView(i, it, list) }
        if (turn >= 0 && turn != before && System.currentTimeMillis() - touched > 4000) list.smoothScrollToPositionFromTop(turn, dp(90).toInt(), 300)
    }

    // ---- corrections

    /** Gives a person a name. Two people with the same name become one: the model sometimes hears one person as two. */
    private fun rename(who: Int) {
        val t = open ?: return
        val field = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS
            setText(names[who] ?: "")
            hint = "Name"
            setSelection(text.length)
        }
        val frame = LinearLayout(this).apply { setPadding(dp(22).toInt(), dp(8).toInt(), dp(22).toInt(), 0); addView(field, LinearLayout.LayoutParams(-1, -2)) }
        val dialog = AlertDialog.Builder(this).setTitle("Who is ${name(who)}?").setView(frame)
            .setPositiveButton(R.string.save) { _, _ ->
                val typed = field.text.toString().trim()
                val same = names.entries.firstOrNull { it.key != who && it.value.equals(typed, ignoreCase = true) }?.key
                if (typed.isNotEmpty() && same != null) for (w in words) if (w.who == who) w.who = same
                keep(t, if (typed.isEmpty() || same != null) names - who else names + (who to typed))
            }.setNegativeButton(R.string.cancel, null).create()
        dialog.window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        dialog.show()
        field.requestFocus()
    }

    /** Gives one line to somebody else. */
    private fun giveLine(turn: Turn) {
        val t = open ?: return
        val known = words.map { it.who }.distinct().sorted()
        val free = (0 until Activity.MAX_PEOPLE).firstOrNull { it !in known }
        val choices = known + listOfNotNull(free)
        AlertDialog.Builder(this).setTitle("Who said this?")
            .setItems(choices.map { if (it == free) "Somebody else" else name(it) }.toTypedArray()) { _, i ->
                for (w in turn.first..turn.last) words[w].who = choices[i]
                keep(t, names)
            }.show()
    }

    private fun keep(t: Transcript, names: Map<Int, String>) {
        val changed = Transcript(t.id, t.title, t.made, t.seconds, words, names)
        saving { store.save(changed) }
        open = changed
        this.names = names
        if (words.none { it.who == only }) only = null
        refresh()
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
        AlertDialog.Builder(this).setTitle("Delete “${t.title}”?").setMessage("The text and this app's copy of the sound go. Your own recording stays where it is.")
            .setPositiveButton(R.string.delete) { _, _ -> store.delete(t.id); shared().deleteRecursively(); goHome() }.setNegativeButton(R.string.cancel, null).show()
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
                text = names[turn.who]?.take(1)?.uppercase() ?: "${turn.who + 1}"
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
            val count = t.words.map { it.who }.distinct().size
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
