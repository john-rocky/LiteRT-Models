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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/** Makes one transcript on a thread of its own: first who speaks when, then the words, each with its person from the start. */
class Work(private val context: Context, private val from: Uri, private val title: String, private val store: Store, private val listener: Listener) {
    /** Everything arrives on the main thread. */
    interface Listener {
        fun onStep(step: Step, part: Float)
        fun onPeople(sound: Sound, activity: Activity)
        fun onWords(words: List<Word>)
        fun onDone(transcript: Transcript, sound: Sound)

        /** [problem] is null when somebody stopped the work. */
        fun onStopped(problem: String?)
    }

    enum class Step { SOUND, PEOPLE, WORDS }

    /** How long the parts took, in seconds. */
    val times = LinkedHashMap<String, Float>()

    private val main = Handler(Looper.getMainLooper())

    private var doing = Step.SOUND
    private var sound: Sound? = null

    /** How long the recording is; 0 until its sound is open. */
    val seconds get() = sound?.seconds ?: 0f

    // The words that wait to be shown. Newer ones take their place: a slow screen never has to catch up.
    private val newest = AtomicReference<List<Word>>()

    @Volatile private var stopped = false

    init {
        thread(name = "work") { run() }
    }

    fun stop() {
        stopped = true
    }

    private fun run() {
        val id = store.newId()
        try {
            val (transcript, sound) = make(id)
            store.save(transcript)
            main.post { if (stopped) end(id, null) else listener.onDone(transcript, sound) }
        } catch (e: CancellationException) {
            main.post { end(id, null) }
        } catch (e: Throwable) {
            Log.e("WhoSaidWhat", "Stopped at $doing", e)
            val problem = inWords(e)
            main.post { end(id, problem) }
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

    private fun make(id: String): Pair<Transcript, Sound> {
        step(Step.SOUND, 0f)
        val sound = time("sound") { Sound.from(context, from, store.soundOf(id), { step(Step.SOUND, it) }, { stopped }) }
        this.sound = sound
        val activity = time("people") {
            PeopleModel(Models.folder(context)).use { model ->
                val mel = MelFrontend(table("frontend_mel128_257.bin"), table("hann400.bin"))
                People(model, mel, table("silence_embeds.bin")).listen(sound.samples, { at, into -> sound.read(at, into) }) { step(Step.PEOPLE, it) }
            }
        }
        main.post { if (!stopped) listener.onPeople(sound, activity) }
        val words = mutableListOf<Word>()
        step(Step.WORDS, 0f)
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
        return Transcript(id, title, System.currentTimeMillis(), sound.seconds, show(words, activity), emptyMap()) to sound
    }

    private fun show(words: List<Word>, activity: Activity): List<Word> {
        val people = whoSaid(words, activity)
        val now = words.mapIndexed { i, word -> Word(word.text, word.start, word.end, people[i]) }
        if (newest.getAndSet(now) == null) main.post { newest.getAndSet(null)?.let { if (!stopped) listener.onWords(it) } }
        return now
    }

    private fun step(step: Step, part: Float) {
        if (stopped) throw CancellationException()
        doing = step
        main.post { if (!stopped) listener.onStep(step, part) }
    }

    private fun <T> time(name: String, what: () -> T): T {
        val start = System.nanoTime()
        return what().also { times[name] = (System.nanoTime() - start) / 1e9f }
    }

    private fun table(name: String): FloatArray {
        val bytes = context.assets.open(name).use { it.readBytes() }
        return FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
    }

    companion object {
        const val NO_SPACE = "There is not enough free space on this phone."
        private const val PIECE = 5120 // 320 ms, one step of the speech model

        /** Whether something could not be written because the phone is full. */
        fun isFull(e: Throwable) = generateSequence(e) { it.cause }.any { "ENOSPC" in it.message.orEmpty() || "No space left" in it.message.orEmpty() }
    }
}
