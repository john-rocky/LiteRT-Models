package io.github.johnrocky.whosaidwhat

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING
import java.util.concurrent.CancellationException
import kotlin.math.abs
import kotlin.math.round

/** A file with pictures, or with nothing the phone can play. */
class NoSound : IOException("This file has no sound.")

class Sound(val file: File) : Closeable {
    private val source = RandomAccessFile(file, "r")
    private val data: Long
    val samples: Long
    val seconds: Float get() = samples / RATE.toFloat()
    private val bytes = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
    private val shorts = ShortArray(bytes.capacity() / 2)

    init {
        try {
            val (offset, size) = header(source)
            data = offset
            samples = size / 2
        } catch (e: Exception) {
            source.close()
            throw e
        }
    }

    @Synchronized
    fun read(from: Long, into: FloatArray, count: Int = into.size) {
        require(count in 0..into.size)
        var i = 0
        while (i < count) {
            val n = minOf(count - i, shorts.size)
            readShorts(minOf(from, samples) + i, shorts, n)
            for (j in 0 until n) into[i + j] = shorts[j] / 32768f
            i += n
        }
    }

    @Synchronized
    fun readShorts(from: Long, into: ShortArray, count: Int): Int {
        require(count in 0..into.size)
        if (count == 0) return 0
        if (from >= samples || from <= -count.toLong()) {
            into.fill(0, 0, count)
            return 0
        }
        val first = maxOf(0L, -from).toInt()
        val start = maxOf(0L, from)
        val actual = minOf((count - first).toLong(), samples - start).toInt()
        val end = first + actual
        into.fill(0, 0, first)
        into.fill(0, end, count)
        source.seek(data + 2 * start)
        var i = first
        while (i < end) {
            val n = minOf(end - i, bytes.capacity() / 2)
            source.readFully(bytes.array(), 0, n * 2)
            bytes.rewind()
            for (j in 0 until n) into[i + j] = bytes.short
            i += n
        }
        return actual
    }

    @Synchronized
    override fun close() = source.close()

    fun peaks(bars: Int): FloatArray {
        val peaks = scanPeaks(bars) { false }
        val scale = peaks.max().coerceAtLeast(1).toFloat()
        return FloatArray(bars) { peaks[it] / scale }
    }

    internal fun waveform(stopped: () -> Boolean) = Waveform(samples, scanPeaks(Waveform.BINS, stopped))

    internal fun waveRows(wave: Waveform, pieces: List<VoicePiece>, stopped: () -> Boolean): Map<Int, FloatArray> =
        RandomAccessFile(file, "r").use { wave.rows(pieces, RATE, PeakReader(it, stopped)::peak) }

    private fun scanPeaks(bars: Int, stopped: () -> Boolean): IntArray {
        require(bars > 0)
        return RandomAccessFile(file, "r").use {
            val reader = PeakReader(it, stopped)
            IntArray(bars) { i -> reader.peak(i * samples / bars, (i + 1L) * samples / bars) }
        }
    }

    private inner class PeakReader(private val file: RandomAccessFile, private val stopped: () -> Boolean) {
        private val bytes = ByteArray(256 * 1024)
        private val pcm = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        private val buffer = ShortArray(pcm.capacity())
        private var start = 0L
        private var end = 0L

        fun peak(from: Long, to: Long): Int {
            var peak = 0
            var at = from
            while (at < to) {
                if (at < start || at >= end) load(at)
                val next = minOf(to, end)
                for (i in (at - start).toInt() until (next - start).toInt()) {
                    peak = maxOf(peak, abs(buffer[i].toInt()))
                }
                at = next
            }
            return peak
        }

        private fun load(at: Long) {
            checkStopped(stopped)
            start = at / buffer.size * buffer.size
            val count = minOf(buffer.size.toLong(), samples - start).toInt()
            file.seek(data + 2 * start)
            file.readFully(bytes, 0, 2 * count)
            pcm.rewind()
            pcm.get(buffer, 0, count)
            end = start + count
        }
    }

    companion object {
        private const val RATE = 16000
        private const val PROGRESS_NS = 100_000_000L

        private fun header(file: RandomAccessFile): Pair<Long, Long> {
            val length = file.length()
            val error = "Expected a 16 kHz mono 16-bit PCM WAV file."
            fun tag() = ByteArray(4).also { file.readFully(it) }.toString(Charsets.US_ASCII)
            require(length >= 12 && tag() == "RIFF") { error }
            file.readInt()
            require(tag() == "WAVE") { error }
            var pcm = false
            var data = -1L
            var size = 0L
            while (file.filePointer <= length - 8) {
                val type = tag()
                val count = Integer.reverseBytes(file.readInt()).toLong() and 0xFFFFFFFFL
                val start = file.filePointer
                when (type) {
                    "fmt " -> {
                        require(count >= 16 && length - start >= 16) { error }
                        val fmt = ByteBuffer.wrap(ByteArray(16).also { file.readFully(it) }).order(ByteOrder.LITTLE_ENDIAN)
                        val encoding = fmt.short.toInt() and 0xFFFF
                        require(fmt.short.toInt() == 1 && fmt.int == RATE && fmt.getShort(14).toInt() == 16) { error }
                        if (encoding != 1) {
                            require(encoding == 0xFFFE && count >= 40 && length - start >= 40) { error }
                            val ext = ByteBuffer.wrap(ByteArray(24).also { file.readFully(it) }).order(ByteOrder.LITTLE_ENDIAN)
                            // Extensible WAV identifies PCM with a subformat GUID.
                            require(ext.short.toInt() >= 22 && ext.short.toInt() == 16 &&
                                ext.getLong(8) == 0x0010000000000001L && ext.getLong(16) == 0x719B3800AA000080L) { error }
                        }
                        pcm = true
                    }
                    "data" -> if (data < 0) {
                        data = start
                        size = if (count == 0L || count == 0xFFFFFFFFL) length - start else count
                        require(size in 2..length - start && size % 2 == 0L) { error }
                        if (count == 0L || count == 0xFFFFFFFFL) break
                    }
                }
                if (pcm && data >= 0) break
                val padded = count + (count and 1L)
                if (padded > length - start) break
                file.seek(start + padded)
            }
            require(pcm && data >= 0) { error }
            return data to size
        }

        fun from(context: Context, uri: Uri, to: File, onProgress: (Float) -> Unit, stopped: () -> Boolean): Sound {
            val part = File(to.path + ".part")
            try {
                checkStopped(stopped)
                onProgress(0f)
                var lastProgress = System.nanoTime()
                var fraction = 0f
                checkStopped(stopped)
                RandomAccessFile(part, "rw").use { wav ->
                    wav.setLength(0)
                    wav.seek(44)
                    decode(context, uri, wav, stopped) { done ->
                        if (done > fraction && done < 1f && System.nanoTime() - lastProgress >= PROGRESS_NS) {
                            onProgress(done)
                            lastProgress = System.nanoTime()
                            fraction = done
                        }
                    }
                    val size = (wav.filePointer - 44).toInt()
                    if (size == 0) throw NoSound()
                    val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
                    header.put("RIFF".toByteArray()).putInt(size + 36).put("WAVEfmt ".toByteArray())
                    header.putInt(16).putShort(1).putShort(1).putInt(RATE).putInt(RATE * 2).putShort(2).putShort(16)
                    header.put("data".toByteArray()).putInt(size)
                    wav.seek(0)
                    wav.write(header.array())
                }
                // Give the final update the same spacing as the intermediate updates.
                while (System.nanoTime() - lastProgress < PROGRESS_NS) {
                    checkStopped(stopped)
                    Thread.sleep(5)
                }
                checkStopped(stopped)
                onProgress(1f)
                checkStopped(stopped)
                Files.move(part.toPath(), to.toPath(), ATOMIC_MOVE, REPLACE_EXISTING)
                return Sound(to)
            } finally {
                part.delete()
            }
        }

        private fun checkStopped(stopped: () -> Boolean) {
            if (stopped()) throw CancellationException()
        }

        private fun decode(context: Context, uri: Uri, wav: RandomAccessFile, stopped: () -> Boolean, progress: (Float) -> Unit) {
            val extractor = MediaExtractor()
            try {
                extractor.setDataSource(context, uri, null)
                val track = (0 until extractor.trackCount).firstOrNull {
                    extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
                } ?: throw NoSound()
                extractor.selectTrack(track)
                val format = extractor.getTrackFormat(track)
                val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
                try {
                    codec.configure(format, null, null, 0)
                    codec.start()
                    drain(codec, extractor, format, wav, stopped, progress)
                } finally {
                    codec.release()
                }
            } finally {
                extractor.release()
            }
        }

        private fun drain(
            codec: MediaCodec,
            extractor: MediaExtractor,
            format: MediaFormat,
            wav: RandomAccessFile,
            stopped: () -> Boolean,
            progress: (Float) -> Unit,
        ) {
            val duration = format.getLong(MediaFormat.KEY_DURATION, 0)
            val start = maxOf(0L, extractor.sampleTime)
            var outFormat = format
            var rate = 0
            var resampler: Resampler? = null
            var mono = FloatArray(0)
            var pcm = ByteBuffer.allocate(0).order(ByteOrder.LITTLE_ENDIAN)
            fun write(samples: FloatArray) {
                if (samples.isEmpty()) return
                val size = samples.size * 2
                if (wav.filePointer + size - 8 > 0xFFFFFFFFL) throw IOException("The decoded sound is too long for WAV.")
                if (pcm.capacity() < size) pcm = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
                pcm.clear()
                for (value in samples) pcm.putShort(round(value * 32768f).toInt().coerceIn(-32768, 32767).toShort())
                wav.write(pcm.array(), 0, size)
            }

            val info = MediaCodec.BufferInfo()
            var inputEnded = false
            var lastActivity = System.nanoTime()
            while (true) {
                checkStopped(stopped)
                while (!inputEnded) {
                    val index = codec.dequeueInputBuffer(0)
                    if (index < 0) break
                    val size = extractor.readSampleData(codec.getInputBuffer(index)!!, 0)
                    if (size < 0) {
                        codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        inputEnded = true
                    } else {
                        val partial = extractor.sampleFlags and MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME != 0
                        val flags = if (partial) MediaCodec.BUFFER_FLAG_PARTIAL_FRAME else 0
                        codec.queueInputBuffer(index, 0, size, extractor.sampleTime, flags)
                        extractor.advance()
                    }
                    lastActivity = System.nanoTime()
                }
                val index = codec.dequeueOutputBuffer(info, 10_000)
                if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    outFormat = codec.outputFormat
                    lastActivity = System.nanoTime()
                } else if (index >= 0) {
                    try {
                        if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) {
                            val newRate = outFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                            if (newRate != rate) {
                                resampler?.let { write(it.finish()) }
                                resampler = Resampler(newRate)
                                rate = newRate
                            }
                            val channels = outFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                            val encoding = outFormat.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                            val sampleBytes = when (encoding) {
                                AudioFormat.ENCODING_PCM_16BIT -> 2
                                AudioFormat.ENCODING_PCM_FLOAT -> 4
                                else -> throw IOException("Unsupported decoded PCM encoding.")
                            }
                            val buffer = codec.getOutputBuffer(index)!!.order(ByteOrder.LITTLE_ENDIAN)
                            buffer.limit(info.offset + info.size)
                            buffer.position(info.offset)
                            val count = info.size / (channels * sampleBytes)
                            if (mono.size < count) mono = FloatArray(count)
                            for (i in 0 until count) {
                                var sum = 0f
                                repeat(channels) { sum += if (sampleBytes == 2) buffer.short / 32768f else buffer.float }
                                mono[i] = sum / channels
                            }
                            write(resampler!!.push(mono, count))
                            if (duration > 0) progress(((info.presentationTimeUs - start).toDouble() / duration).toFloat().coerceIn(0f, 1f))
                            lastActivity = System.nanoTime()
                        }
                    } finally {
                        codec.releaseOutputBuffer(index, false)
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
                if (System.nanoTime() - lastActivity >= 2_000_000_000L) {
                    // Some decoders drain their PCM without returning the end flag.
                    if (inputEnded && resampler != null) break
                    throw IOException("The audio decoder stopped responding.")
                }
            }
            resampler?.let { write(it.finish()) }
        }
    }
}
