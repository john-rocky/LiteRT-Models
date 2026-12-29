package io.github.johnrocky.flyertocalendar

import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.CalendarContract
import android.provider.CalendarContract.Events
import android.text.format.DateFormat
import android.util.Log
import android.view.View
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.core.content.FileProvider
import java.io.File
import java.time.LocalDate
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/** The model and its one thread belong to the app, not to a screen: a screen that is made anew goes on with them, and the model is never there twice. */
private object Shared {
    val model: ExecutorService = Executors.newSingleThreadExecutor()
    @Volatile var reader: Reader? = null
    @Volatile var screens = 0
    @Volatile var copiedAgain = false
}

class MainActivity : ComponentActivity() {
    private val photos = Executors.newSingleThreadExecutor()
    @Volatile private var turn = 0
    // What the button hands to the calendar: the event on the card, or all of the list, or the one that was tapped there.
    private var chosen = NONE
    // What there is to say about the photo goes before what there is to say about the model.
    private var aboutModel = ""
    private var aboutPhoto = ""
    private val pick = registerForActivityResult(PickVisualMedia()) { uri -> if (uri != null) open(uri) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Shared.screens++
        setContentView(R.layout.activity_main)
        view<View>(R.id.photo).clipToOutline = true
        view<View>(R.id.choose).setOnClickListener { pick.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }
        view<View>(R.id.example).setOnClickListener { read { ImageDecoder.createSource(assets, "example.jpg") } }
        view<View>(R.id.schedule).setOnClickListener { read { ImageDecoder.createSource(assets, "schedule.jpg") } }
        view<View>(R.id.add).setOnClickListener { if (chosen.size > 1) addAll() else addToCalendar(chosen[0]) }
        tell(if (Shared.reader == null) getString(R.string.loading) else "", "")
        Shared.model.execute { reader() }
        // Opened again from the list of recent apps, it still carries the photo of last time.
        if (savedInstanceState == null && intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY == 0) take(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        take(intent)
    }

    override fun onDestroy() {
        turn = -1
        // A new screen can be there before this one goes: then the model is at work for that one.
        if (--Shared.screens == 0) {
            Shared.reader?.stop()
            // After the photo that is being opened, if there is one: it still hands its work to the model.
            if (isFinishing) photos.execute { Shared.model.execute { if (Shared.screens == 0) { Shared.reader?.close(); Shared.reader = null } } }
        }
        photos.shutdown()
        super.onDestroy()
    }

    /** The model, made ready if it is not. Null if that failed: the screen says why, and the next photo tries again. */
    private fun reader(): Reader? {
        Shared.reader?.let { say(model = ""); return it }
        if (turn < 0) return null
        try {
            if (!Models.ready(this)) {
                var shown = -1
                Models.unpack(this) { part ->
                    val percent = (part * 100).toInt()
                    if (percent != shown) {
                        shown = percent
                        say(model = getString(R.string.unpacking, percent))
                    }
                }
            }
            say(model = getString(R.string.loading))
            val began = SystemClock.elapsedRealtime()
            val cache = File(cacheDir, "gpu")
            Shared.reader = runCatching { Reader(Models.file(this), cache) }.getOrElse { failure ->
                Log.w(TAG, "The model did not start, once more without its prepared GPU programs.", failure)
                cache.deleteRecursively()
                Reader(Models.file(this), cache)
            }
            val loaded = SystemClock.elapsedRealtime()
            // While the person still chooses a photo. The first one is then read as fast as the next ones.
            Shared.reader?.warmUp()
            Log.i(TAG, "The model is ready after ${SystemClock.elapsedRealtime() - began} ms, ${SystemClock.elapsedRealtime() - loaded} ms of them for its first conversation.")
            say(model = "")
        } catch (failure: Throwable) {
            Log.e(TAG, "The model did not start.", failure)
            if (failure is Reader.Stuck) Shared.reader = null
            // The copy of the model may be damaged: once, a new copy is taken out of the app.
            if (Shared.reader == null && !Shared.copiedAgain) {
                Shared.copiedAgain = true
                Models.file(this).delete()
                return reader()
            }
            say(model = getString(R.string.no_model, failure.message.orEmpty()))
        }
        return Shared.reader
    }

    /** A photo shared from another app, or a test file by its name, with its own question if it brings one. */
    private fun take(intent: Intent) {
        intent.getStringExtra("file")?.let { name -> return read(name, intent.getStringExtra("ask") ?: Reader.ASK) { ImageDecoder.createSource(File(filesDir, "inputs/${File(name).name}")) } }
        val uri = when (intent.action) {
            Intent.ACTION_SEND -> @Suppress("DEPRECATION") intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
            Intent.ACTION_VIEW -> intent.data
            else -> null
        }
        if (uri != null) open(uri)
    }

    private fun open(uri: Uri) = read { ImageDecoder.createSource(contentResolver, uri) }

    private fun read(name: String? = null, ask: String = Reader.ASK, source: () -> ImageDecoder.Source) {
        val mine = ++turn
        Log.i(TAG, "A photo came.")
        Shared.reader?.stop()
        tell(aboutModel, "")
        show(NONE, reading = true)
        photos.execute {
            val photo = runCatching { Photo.from(source()) }.getOrElse {
                Log.e(TAG, "The photo did not open.", it)
                return@execute on(mine) {
                    view<ImageView>(R.id.photo).setImageDrawable(null)
                    view<View>(R.id.card).visibility = View.GONE
                    view<View>(R.id.empty).visibility = View.VISIBLE
                    show(NONE, reading = false)
                    tell(aboutModel, getString(R.string.no_photo))
                }
            }
            on(mine) {
                view<View>(R.id.empty).visibility = View.GONE
                view<View>(R.id.card).visibility = View.VISIBLE
                view<ImageView>(R.id.photo).setImageBitmap(photo.bitmap)
            }
            Shared.model.execute {
                if (mine != turn) return@execute
                val reader = reader() ?: return@execute on(mine) { show(NONE, reading = false) }
                on(mine) { tell(aboutModel, getString(R.string.reading)) }
                val began = SystemClock.elapsedRealtime()
                try {
                    val today = LocalDate.now()
                    val monthFirst = DateFormat.getDateFormatOrder(this).let { it.indexOf('M') < it.indexOf('d') }
                    fun events(text: String) = readEvents(text, today, monthFirst).ifEmpty { listOf(readEvent(text, today, monthFirst)) }
                    var found = NONE
                    fun put(question: String) = reader.read(photo.png, question) { text ->
                        if (mine != turn) reader.stop()
                        // Only whole lines: half a line can look like another date.
                        val soFar = events(text.substringBeforeLast('\n', ""))
                        // A list on the screen gives way only to a longer one: the last title of an answer comes after its date.
                        if (found[0].date == null || soFar.size > found.size) on(mine) { show(soFar, reading = true) }
                    }
                    var answer = put(ask)
                    found = events(answer)
                    // Several events, or as many lines as a programme has: once more, now every line in its place, for the list.
                    if ((found.size > 1 || answer.lines().count(String::isNotBlank) >= PROGRAMME) && mine == turn) {
                        val all = put(Reader.ALL)
                        // For one event the short answer is the better one.
                        events(all).let { if (it.size > 1 || found[0].date == null) found = it }
                        answer += "\n---\n$all"
                    }
                    val seconds = (SystemClock.elapsedRealtime() - began) / 1000f
                    if (name != null && mine == turn) record(name, answer, found, seconds)
                    on(mine) { pick(found, null, seconds) }
                } catch (failure: Throwable) {
                    Log.e(TAG, "The model stopped.", failure)
                    if (failure is Reader.Stuck) Shared.reader = null
                    on(mine) { show(NONE, reading = false); tell(aboutModel, getString(R.string.stopped, failure.message.orEmpty())) }
                }
            }
        }
    }

    /** All of a list go to the calendar, or the one that the person taps; a second tap takes that back. */
    private fun pick(found: List<Event>, at: Int?, seconds: Float) {
        show(found, reading = false, at) { pick(found, if (it == at) null else it, seconds) }
        val odd = chosen.firstNotNullOfOrNull { it.weekday }
        tell(aboutModel, when {
            chosen[0].empty -> getString(R.string.nothing)
            odd != null -> getString(R.string.weekday, odd.getDisplayName(TextStyle.FULL, Locale.ENGLISH))
            chosen.size > 1 -> getString(R.string.several, seconds)
            found.size > 1 -> getString(R.string.one_of_several, found.size)
            else -> getString(R.string.done, seconds)
        })
    }

    /** One event stands on a card, several stand in a list. */
    private fun show(found: List<Event>, reading: Boolean, at: Int? = null, tap: (Int) -> Unit = {}) {
        chosen = if (at == null) found else listOf(found[at])
        fun line(view: TextView, text: String?, none: Int, colour: Int = R.color.ink) = view.apply {
            val now = text ?: if (reading) "" else getString(none)
            if (this.text.toString() == now) return@apply
            this.text = now
            setTextColor(getColor(if (text == null) R.color.soft else colour))
            alpha = 0f
            animate().alpha(1f).setDuration(180)
        }
        val several = found.size > 1
        view<View>(R.id.card).visibility = if (several || view<View>(R.id.empty).visibility == View.VISIBLE) View.GONE else View.VISIBLE
        val list = view<ScrollView>(R.id.list)
        val rows = view<LinearLayout>(R.id.rows)
        list.visibility = if (several) View.VISIBLE else View.GONE
        if (several) {
            list.layoutParams = list.layoutParams.apply { height = if (found.size > 3) resources.getDimensionPixelSize(R.dimen.list) else WRAP_CONTENT }
            while (rows.childCount > found.size) rows.removeViewAt(found.size)
            found.forEachIndexed { i, one ->
                val row = rows.getChildAt(i) ?: layoutInflater.inflate(R.layout.row, rows, false).also(rows::addView)
                val picked = !reading && i == at
                line(row.findViewById(R.id.name), one.title, R.string.no_title).maxLines = if (picked) 3 else 1
                line(row.findViewById(R.id.details), one.details(), R.string.no_date, R.color.soft).maxLines = if (picked) 4 else 1
                row.isSelected = picked
                row.isEnabled = !reading
                row.setOnClickListener { tap(i) }
            }
        } else {
            rows.removeAllViews()
            list.scrollTo(0, 0)
            val event = found[0]
            line(view(R.id.title), event.title, R.string.no_title)
            line(view(R.id.date), event.date?.format(DateTimeFormatter.ofPattern("EEEE, MMMM d, yyyy", Locale.ENGLISH)), R.string.no_date)
            line(view(R.id.time), event.hours(), R.string.no_time)
            line(view(R.id.place), event.place, R.string.no_place)
        }
        view<Button>(R.id.add).apply {
            isEnabled = !reading && !chosen[0].empty
            alpha = if (isEnabled) 1f else 0.35f
            text = if (chosen.size > 1) getString(R.string.add_all, chosen.size) else getString(R.string.add)
        }
    }

    private fun Event.hours() = start?.let { listOfNotNull(it, end).joinToString(" – ") { t -> t.format(CLOCK) } }

    /** The day with its year only where the weekday and the month could mean another one. */
    private fun Event.details() = listOfNotNull(
        date?.let { it.format(DateTimeFormatter.ofPattern(if (it < LocalDate.now().plusMonths(11)) "EEE, MMM d" else "EEE, MMM d, yyyy", Locale.ENGLISH)) }, hours(), place,
    ).joinToString(" · ")

    /** Opens the phone's own calendar with the fields filled in. Nothing is saved until the person saves it there. */
    private fun addToCalendar(event: Event) {
        val intent = Intent(Intent.ACTION_INSERT, Events.CONTENT_URI)
        event.title?.let { intent.putExtra(Events.TITLE, it) }
        event.place?.let { intent.putExtra(Events.EVENT_LOCATION, it) }
        val (from, to) = event.span()
        // An all-day event stands in UTC.
        val zone = if (event.start == null) ZoneOffset.UTC else ZoneId.systemDefault()
        intent.putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, from.atZone(zone).toInstant().toEpochMilli())
        intent.putExtra(CalendarContract.EXTRA_EVENT_END_TIME, to.atZone(zone).toInstant().toEpochMilli())
        intent.putExtra(CalendarContract.EXTRA_EVENT_ALL_DAY, event.start == null)
        start(intent, R.string.no_calendar)
    }

    /** The same for a whole list: the calendar opens it as a file, shows the events and asks before it saves them. */
    private fun addAll() {
        val file = File(File(cacheDir, "events").apply { mkdirs() }, "events.ics").apply { writeText(calendarFile(chosen)) }
        val intent = Intent(Intent.ACTION_VIEW).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            .setDataAndType(FileProvider.getUriForFile(this, "$packageName.files", file), "text/calendar")
        start(intent, R.string.one_by_one)
    }

    private fun start(intent: Intent, otherwise: Int) = try {
        startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(this, otherwise, Toast.LENGTH_LONG).show()
    }

    private fun record(name: String, answer: String, found: List<Event>, seconds: Float) {
        val file = File(File(filesDir, "runs").apply { mkdirs() }, "${File(name).name}.txt")
        file.writeText("seconds $seconds\n${found.joinToString("\n")}\n---\n$answer\n")
    }

    private fun say(model: String) = runOnUiThread { if (turn >= 0) tell(model, aboutPhoto) }

    private fun tell(model: String, photo: String) {
        aboutModel = model
        aboutPhoto = photo
        view<TextView>(R.id.status).text = photo.ifEmpty { model }
    }

    private fun on(mine: Int, action: () -> Unit) = runOnUiThread { if (mine == turn) action() }

    private fun <T : View> view(id: Int): T = findViewById(id)

    private companion object {
        const val TAG = "FlyerToCalendar"
        val NONE = listOf(Event())
        const val PROGRAMME = 9
        val CLOCK: DateTimeFormatter = DateTimeFormatter.ofPattern("h:mm a", Locale.ENGLISH)
    }
}
