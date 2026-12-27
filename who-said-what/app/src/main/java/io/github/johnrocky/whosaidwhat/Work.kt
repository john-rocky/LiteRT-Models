package io.github.johnrocky.whosaidwhat

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import io.github.johnrocky.whosaidwhat.people.Activity
import io.github.johnrocky.whosaidwhat.people.MelFrontend
import io.github.johnrocky.whosaidwhat.people.People
import io.github.johnrocky.whosaidwhat.people.PeopleModel
import io.github.johnrocky.whosaidwhat.speech.SpeechModel
import io.github.johnrocky.whosaidwhat.speech.Vocabulary
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/** Makes one transcript on a thread of its own: first who speaks when, then the words, each with its person from the start. */
class Work internal constructor(
    private val title: String,
    private val store: Store,
    private val listener: Listener,
    private val post: (() -> Unit) -> Unit,
    private val openSound: (File, (Float) -> Unit, () -> Boolean) -> Sound,
    private val findPeople: (Sound, (Float) -> Unit) -> Activity,
    private val write: (Work, Sound, Activity) -> List<Word>,
) {
    constructor(context: Context, from: Uri, title: String, store: Store, listener: Listener) : this(
        title, store, listener, Handler(Looper.getMainLooper()).let { main -> { main.post(it) } },
        { file, part, stopped -> Sound.from(context, from, file, part, stopped) },
        { sound, part -> hearPeople(context, sound, part) },
        { work, sound, people -> work.writeWords(context, sound, people) },
    )

    /** Everything arrives on the main thread. */
    interface Listener {
        fun onStep(step: Step, part: Float)
        fun onSound(sound: Sound, wave: Waveform)
        fun onPeople(pieces: List<VoicePiece>, bars: Map<Int, FloatArray>)
        fun onWords(words: List<Word>)
        fun onDone(transcript: Transcript)

        /** [problem] is null when somebody stopped the work. */
        fun onStopped(problem: String?)
    }

    enum class Step { SOUND, PEOPLE, WORDS }

    /** How long the parts took, in seconds. */
    val times = LinkedHashMap<String, Float>()

    private var doing = Step.SOUND
    private var sound: Sound? = null

    /** How long the recording is; 0 until its sound is open. */
    val seconds get() = sound?.seconds ?: 0f

    // The words that wait to be shown. Newer ones take their place: a slow screen never has to catch up.
    private val newest = AtomicReference<List<Word>>()

    @Volatile private var stopped = false
    private val start = CountDownLatch(1)

    init {
        thread(name = "work") { run() }
    }

    fun go() = start.countDown()

    fun stop() {
        stopped = true
        go()
    }

    private fun run() {
        val id = store.newId()
        try {
            val transcript = make(id)
            store.save(transcript)
            post { if (stopped) end(id, null) else listener.onDone(transcript) }
        } catch (e: CancellationException) {
            post { end(id, null) }
        } catch (e: Throwable) {
            Log.e("WhoSaidWhat", "Stopped at $doing", e)
            val problem = inWords(e)
            post { end(id, if (stopped) null else problem) }
        }
    }

    /** Nothing stays of a recording that was not written down to its end. */
    private fun end(id: String, problem: String?) {
        sound?.close()
        store.delete(id)
        listener.onStopped(problem)
    }

    private fun inWords(e: Throwable): String {
        return when {
            isFull(e) -> NO_SPACE
            e is OutOfMemoryError -> "This phone does not have enough free memory. Close other apps and try again."
            e is NoSound -> e.message!!
            doing == Step.SOUND -> "The phone could not read the sound in this file."
            else -> "One of the two models stopped.\n\n${e.message ?: e.javaClass.simpleName}"
        }
    }

    private fun make(id: String): Transcript {
        step(Step.SOUND, 0f)
        val sound = time("sound") { openSound(store.soundOf(id), { step(Step.SOUND, it) }, { stopped }) }
        this.sound = sound
        val wave = sound.waveform { stopped }
        post { if (!stopped) listener.onSound(sound, wave) }
        start.await()
        step(Step.PEOPLE, 0f)
        val activity = time("people") { findPeople(sound) { step(Step.PEOPLE, it) } }
        val rate = Activity.FRAMES_PER_SECOND.toFloat()
        val pieces = activity.stretches().map { VoicePiece(it[0] / rate, it[1] / rate, it[2]) }
        val bars = sound.waveRows(wave, pieces) { stopped }
        post { if (!stopped) listener.onPeople(pieces, bars) }
        step(Step.WORDS, 0f)
        val words = show(write(this, sound, activity), activity)
        return Transcript(id, title, System.currentTimeMillis(), sound.seconds, words, emptyMap(), pieces)
    }

    private fun writeWords(context: Context, sound: Sound, activity: Activity): List<Word> {
        val words = mutableListOf<Word>()
        time("open") { SpeechModel(Models.folder(context)) }.use { speech ->
            val vocabulary = Vocabulary(context.assets.open("tokenizer.json").bufferedReader().readText())
            time("words") {
                val piece = FloatArray(PIECE)
                var at = 0L
                var next = 0L
                while (at < sound.samples) {
                    val count = minOf(PIECE.toLong(), sound.samples - at).toInt()
                    sound.read(at, piece, count)
                    vocabulary.write(speech.push(piece.copyOf(count)), words)
                    at += count
                    step(Step.WORDS, at.toFloat() / sound.samples)
                    // Ten times a second; less often when a long text makes it slow, so that it never takes more than a tenth of the time.
                    if (System.nanoTime() > next) {
                        val began = System.nanoTime()
                        show(words, activity)
                        next = System.nanoTime() + maxOf(100_000_000L, 10 * (System.nanoTime() - began))
                    }
                }
                vocabulary.write(speech.finish(), words)
            }
        }
        return words
    }

    private fun show(words: List<Word>, activity: Activity): List<Word> {
        val people = whoSaid(words, activity)
        val now = words.mapIndexed { i, word -> Word(word.text, word.start, word.end, people[i]) }
        if (newest.getAndSet(now) == null) post { newest.getAndSet(null)?.let { if (!stopped) listener.onWords(it) } }
        return now
    }

    private fun step(step: Step, part: Float) {
        if (stopped) throw CancellationException()
        doing = step
        post { if (!stopped) listener.onStep(step, part) }
    }

    private fun <T> time(name: String, what: () -> T): T {
        val start = System.nanoTime()
        return what().also { times[name] = (System.nanoTime() - start) / 1e9f }
    }

    companion object {
        const val NO_SPACE = "There is not enough free space on this phone."
        private const val PIECE = 5120 // 320 ms, one step of the speech model

        private fun hearPeople(context: Context, sound: Sound, part: (Float) -> Unit): Activity {
            fun table(name: String): FloatArray {
                val bytes = context.assets.open(name).use { it.readBytes() }
                return FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
            }
            return PeopleModel(Models.folder(context)).use { model ->
                val mel = MelFrontend(table("frontend_mel128_257.bin"), table("hann400.bin"))
                People(model, mel, table("silence_embeds.bin")).listen(sound.samples, { at, into -> sound.read(at, into) }, part)
            }
        }

        /** Whether something could not be written because the phone is full. */
        fun isFull(e: Throwable) = generateSequence(e) { it.cause }.any { "ENOSPC" in it.message.orEmpty() || "No space left" in it.message.orEmpty() }
    }
}
