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
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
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
}

class MainActivity : ComponentActivity() {
    private val photos = Executors.newSingleThreadExecutor()
    @Volatile private var turn = 0
    private var event = Event()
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
        view<View>(R.id.add).setOnClickListener { addToCalendar() }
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
        show(Event(), reading = true)
        photos.execute {
            val photo = runCatching { Photo.from(source()) }.getOrElse {
                Log.e(TAG, "The photo did not open.", it)
                return@execute on(mine) { show(Event(), reading = false); tell(aboutModel, getString(R.string.no_photo)) }
            }
            on(mine) {
                view<View>(R.id.empty).visibility = View.GONE
                view<View>(R.id.card).visibility = View.VISIBLE
                view<ImageView>(R.id.photo).setImageBitmap(photo.bitmap)
            }
            Shared.model.execute {
                if (mine != turn) return@execute
                val reader = reader() ?: return@execute on(mine) { show(Event(), reading = false) }
                on(mine) { tell(aboutModel, getString(R.string.reading)) }
                val began = SystemClock.elapsedRealtime()
                try {
                    val today = LocalDate.now()
                    val monthFirst = DateFormat.getDateFormatOrder(this).let { it.indexOf('M') < it.indexOf('d') }
                    // Only whole lines: half a line can look like another date.
                    val answer = reader.read(photo.png, ask) { text ->
                        if (mine != turn) reader.stop()
                        on(mine) { show(readEvent(text.substringBeforeLast('\n', ""), today, monthFirst), reading = true) }
                    }
                    val seconds = (SystemClock.elapsedRealtime() - began) / 1000f
                    val found = readEvent(answer, today, monthFirst)
                    if (name != null && mine == turn) record(name, answer, found, seconds)
                    on(mine) {
                        show(found, reading = false)
                        tell(aboutModel, when {
                            found.empty -> getString(R.string.nothing)
                            found.weekday != null -> getString(R.string.weekday, found.weekday.getDisplayName(TextStyle.FULL, Locale.ENGLISH))
                            else -> getString(R.string.done, seconds)
                        })
                    }
                } catch (failure: Throwable) {
                    Log.e(TAG, "The model stopped.", failure)
                    if (failure is Reader.Stuck) Shared.reader = null
                    on(mine) { show(Event(), reading = false); tell(aboutModel, getString(R.string.stopped, failure.message.orEmpty())) }
                }
            }
        }
    }

    private fun show(found: Event, reading: Boolean) {
        event = found
        fun line(id: Int, text: String?, none: Int) = view<TextView>(id).apply {
            val now = text ?: if (reading) "" else getString(none)
            if (this.text.toString() == now) return@apply
            this.text = now
            setTextColor(getColor(if (text == null) R.color.soft else R.color.ink))
            alpha = 0f
            animate().alpha(1f).setDuration(180)
        }
        line(R.id.title, found.title, R.string.no_title)
        line(R.id.date, found.date?.format(DateTimeFormatter.ofPattern("EEEE, MMMM d, yyyy", Locale.ENGLISH)), R.string.no_date)
        line(R.id.time, found.start?.let { listOfNotNull(it, found.end).joinToString(" – ") { t -> t.format(CLOCK) } }, R.string.no_time)
        line(R.id.place, found.place, R.string.no_place)
        view<View>(R.id.add).isEnabled = !reading && !found.empty
        view<View>(R.id.add).alpha = if (!reading && !found.empty) 1f else 0.35f
    }

    /** Opens the phone's own calendar with the fields filled in. Nothing is saved until the person saves it there. */
    private fun addToCalendar() {
        val intent = Intent(Intent.ACTION_INSERT, Events.CONTENT_URI)
        event.title?.let { intent.putExtra(Events.TITLE, it) }
        event.place?.let { intent.putExtra(Events.EVENT_LOCATION, it) }
        event.date?.let { date ->
            val start = event.start
            // An all-day event stands in UTC and ends at the next midnight.
            val zone = if (start == null) ZoneOffset.UTC else ZoneId.systemDefault()
            val begin = if (start == null) date.atStartOfDay(zone) else date.atTime(start).atZone(zone)
            val end = when {
                start == null -> begin.plusDays(1)
                event.end == null -> begin.plusHours(1)
                else -> date.atTime(event.end).atZone(zone).let { if (it.isAfter(begin)) it else it.plusDays(1) }
            }
            intent.putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, begin.toInstant().toEpochMilli())
            intent.putExtra(CalendarContract.EXTRA_EVENT_END_TIME, end.toInstant().toEpochMilli())
            intent.putExtra(CalendarContract.EXTRA_EVENT_ALL_DAY, start == null)
        }
        try {
            startActivity(intent)
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(this, R.string.no_calendar, Toast.LENGTH_LONG).show()
        }
    }

    private fun record(name: String, answer: String, found: Event, seconds: Float) {
        val file = File(File(filesDir, "runs").apply { mkdirs() }, "${File(name).name}.txt")
        file.writeText("seconds $seconds\n$found\n---\n$answer\n")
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
        val CLOCK: DateTimeFormatter = DateTimeFormatter.ofPattern("h:mm a", Locale.ENGLISH)
    }
}
