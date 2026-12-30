package com.tinyasrlive

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

/** A sound that is read once from its start to its end. Only the part that is still needed stays in memory. */
internal abstract class Sound : AutoCloseable {
    private var held = FloatArray(1 shl 18)
    private var first = 0L // the place of held[0] in the sound
    private var count = 0
    protected var ended = false

    /** Samples read so far, at 16 kHz. */
    val samples get() = first + count

    /** The length in seconds if the file names it, else 0. */
    open val seconds get() = 0.0

    /** Reads a little more, or sets [ended]. */
    protected abstract fun more()

    fun put(v: Float) {
        if (count == held.size) held = held.copyOf(2 * count)
        held[count++] = v
    }

    /** Up to [size] samples from the place [from]. What stands before [from] is forgotten. */
    fun part(from: Long, size: Int): FloatArray {
        while (!ended && samples < from + size) more()
        val drop = (from - first).coerceIn(0, count.toLong()).toInt()
        held.copyInto(held, 0, drop, count)
        first += drop
        count -= drop
        return held.copyOf(min(size, count))
    }

    override fun close() {}
}

/** Sound that is in memory already. */
internal class Samples(private val x: FloatArray) : Sound() {
    override val seconds get() = x.size / Mel.RATE.toDouble()
    override fun more() {
        x.forEach(::put)
        ended = true
    }
}

/** The sound track of a file (audio or video) as one channel of 16 kHz samples. */
internal class SoundFile(context: Context, uri: Uri) : Sound() {
    private val extractor = MediaExtractor()
    private var codec: MediaCodec? = null
    private val info = MediaCodec.BufferInfo()
    private var resampler: Resampler? = null
    private var channels = 1
    private var float = false
    private var sent = false
    override var seconds = 0.0
        private set

    init {
        try {
            extractor.setDataSource(context, uri, null)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)!!.startsWith("audio/")
            } ?: error("this file has no sound.")
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            if (format.containsKey(MediaFormat.KEY_DURATION)) seconds = format.getLong(MediaFormat.KEY_DURATION) / 1e6
            codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!).apply {
                configure(format, null, null, 0)
                start()
            }
        } catch (e: Throwable) {
            close()
            throw e
        }
    }

    override fun more() {
        val codec = codec!!
        if (!sent) {
            val i = codec.dequeueInputBuffer(5000)
            if (i >= 0) {
                val n = extractor.readSampleData(codec.getInputBuffer(i)!!, 0)
                if (n < 0) {
                    codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    sent = true
                } else {
                    codec.queueInputBuffer(i, 0, n, extractor.sampleTime, 0)
                    extractor.advance()
                }
            }
        }
        val i = codec.dequeueOutputBuffer(info, 5000)
        if (i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED || (i >= 0 && resampler == null)) {
            val format = codec.outputFormat
            channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            float = format.containsKey(MediaFormat.KEY_PCM_ENCODING) &&
                format.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
            if (resampler == null) resampler = Resampler(format.getInteger(MediaFormat.KEY_SAMPLE_RATE), this)
        }
        if (i < 0) return
        val data = codec.getOutputBuffer(i)!!.order(ByteOrder.nativeOrder())
        data.position(info.offset).limit(info.offset + info.size)
        resampler!!.add(mono(data, channels, float))
        codec.releaseOutputBuffer(i, false)
        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
            resampler!!.finish()
            ended = true
        }
    }

    override fun close() {
        codec?.release()
        codec = null
        extractor.release()
    }

    private fun mono(data: ByteBuffer, channels: Int, float: Boolean): FloatArray {
        val n = data.remaining() / (if (float) 4 else 2) / channels
        val floats = if (float) data.asFloatBuffer() else null
        val shorts = if (float) null else data.asShortBuffer()
        return FloatArray(n) { i ->
            var sum = 0f
            for (c in 0 until channels) sum += floats?.get(i * channels + c) ?: (shorts!!.get(i * channels + c) / 32768f)
            sum / channels
        }
    }

    /** To 16 kHz with a windowed sinc filter, 16 zero crossings to each side. */
    private class Resampler(private val from: Int, private val out: Sound) {
        private val cut = min(1.0, Mel.RATE.toDouble() / from) * 0.95
        private val reach = ceil(16 / cut).toInt()
        private val table = FloatArray(reach * FINE + 2) {
            val t = it.toDouble() / FINE
            if (t >= reach) 0f else {
                val a = PI * t * cut
                ((if (t == 0.0) 1.0 else sin(a) / a) * cut * (0.5 + 0.5 * cos(PI * t / reach))).toFloat()
            }
        }
        private var held = FloatArray(reach) // sound before the first sample is silence
        private var first = -reach.toLong() // the place of held[0] in the recording
        private var made = 0L

        fun add(x: FloatArray) {
            if (from == Mel.RATE) return x.forEach(out::put)
            held += x
            while (true) {
                val at = made * from.toDouble() / Mel.RATE
                val start = floor(at).toLong() - reach + 1
                if (start + 2 * reach > first + held.size) break
                var sum = 0f
                for (k in 0 until 2 * reach) {
                    val d = abs(at - (start + k)) * FINE
                    val i = d.toInt()
                    if (i >= reach * FINE) continue
                    sum += held[(start + k - first).toInt()] * (table[i] + (d - i).toFloat() * (table[i + 1] - table[i]))
                }
                out.put(sum)
                made++
            }
            val keep = (floor(made * from.toDouble() / Mel.RATE).toLong() - reach + 1 - first).toInt().coerceIn(0, held.size)
            held = held.copyOfRange(keep, held.size)
            first += keep
        }

        fun finish() {
            if (from != Mel.RATE) add(FloatArray(reach))
        }

        private companion object {
            const val FINE = 64
        }
    }
}

/** The text of a recording of any length. */
internal object Recording {
    /** It is cut after a sentence or at a quiet place; [show] gets every new part and the time it reaches. */
    fun transcribe(asr: TinyAsr, language: Int, sound: Sound, stop: () -> Boolean, show: (String, Double) -> Unit) {
        val most = PART * Mel.RATE
        var at = 0.0
        while (!stop()) {
            val from = (max(0.0, at - KEEP) * Mel.RATE).roundToLong()
            val start = from / Mel.RATE.toDouble()
            val x = sound.part(from, most + 1) // one more tells whether the recording goes on
            if (x.isEmpty()) break
            var words = asr.words(asr.recognize(x.copyOf(min(most, x.size)), language), language, start)
            if (at > 0) words = words.filter { it.start >= at - EARLY }
            if (x.size <= most) {
                show(words.joinToString("") { it.text }, sound.samples / Mel.RATE.toDouble())
                break
            }
            var cut = start + PART
            if (words.size > 1) {
                // A pause after the last word is a place too.
                val starts = words.map { it.start } + if (cut - words.last().end > 0.5) listOf(cut) else listOf()
                val all = 1 until starts.size
                val places = all.filter { words[it - 1].endsSentence && starts[it] > at + 5 }.takeLast(1)
                    .ifEmpty { all.filter { starts[it] > at + 9 } }.ifEmpty { listOf(words.size - 1) }
                val best = places.map { it to quietest(x, from, words[it - 1].end, starts[it]) }.minBy { it.second.first }
                cut = best.second.second
                words = words.take(best.first)
            }
            at = cut
            show(words.joinToString("") { it.text }, at)
        }
    }

    /** Loudness and time of the quietest 0.2 s between two times. x[0] is the sample [from] of the recording. */
    private fun quietest(x: FloatArray, from: Long, a: Double, b: Double): Pair<Float, Double> {
        var best = Float.MAX_VALUE to a
        var i = ((a * Mel.RATE).roundToLong() - from).toInt()
        val last = min(x.size, ((max(b, a + 0.2) * Mel.RATE).roundToLong() - from).toInt()) - 3200
        while (i <= last) {
            var sum = 0f
            for (k in i until i + 3200) sum += x[k] * x[k]
            if (sum < best.first) best = sum to (from + i + 1600) / Mel.RATE.toDouble()
            i += Mel.HOP
        }
        return best
    }

    private const val PART = 19 // seconds that fit the longest window with its silence
    private const val KEEP = 0.5 // seconds before a cut that the model hears again: without them it loses the first words
    private const val EARLY = 0.12 // a word can start a little before the cut
}
