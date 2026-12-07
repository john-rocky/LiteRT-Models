package com.fluidspeech.demo

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal fun openAudio(context: Context, uri: Uri): Samples {
    val input = requireNotNull(context.contentResolver.openInputStream(uri))
    try { PcmWav.open(input)?.let { return it } } catch (e: Throwable) { input.close(); throw e }
    input.close()
    return CodecSamples(context, uri)
}

/** Decodes one codec buffer at a time. The rational phase survives both codec and ASR boundaries. */
private class CodecSamples(context: Context, uri: Uri) : Samples {
    private val extractor = MediaExtractor()
    private var codec: MediaCodec? = null
    private val info = MediaCodec.BufferInfo()
    private var pcm = ByteBuffer.allocate(0)
    private var index = -1
    private var endInput = false
    private var endOutput = false
    private var rate = 0
    private var channels = 0
    private var encoding = AudioFormat.ENCODING_PCM_16BIT
    private var frame = 0f
    private var inputTicks = 0
    private var outputTicks = 0
    private var area = 0.0

    init {
        try {
            extractor.setDataSource(context, uri, null)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("No decodable audio track")
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            setFormat(format)
            val mime = requireNotNull(format.getString(MediaFormat.KEY_MIME))
            if (mime != "audio/raw") {
                val decoder = MediaCodec.createDecoderByType(mime)
                codec = decoder
                decoder.configure(format, null, null, 0)
                decoder.start()
            }
        } catch (e: Throwable) { close(); throw e }
    }

    private fun setFormat(format: MediaFormat) {
        rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        require(rate > 0 && channels > 0)
        encoding = format.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
    }

    private fun nextBuffer(): Boolean {
        val decoder = codec
        if (decoder == null) {
            val size = extractor.sampleSize
            if (size < 0) return false
            require(size <= Int.MAX_VALUE)
            if (pcm.capacity() < size) pcm = ByteBuffer.allocate(size.toInt())
            pcm.clear()
            val n = extractor.readSampleData(pcm, 0)
            pcm.position(0).limit(n)
            pcm.order(ByteOrder.LITTLE_ENDIAN)
            extractor.advance()
            return true
        }
        if (index >= 0) { decoder.releaseOutputBuffer(index, false); index = -1 }
        while (!endOutput) {
            if (!endInput) {
                val i = decoder.dequeueInputBuffer(0)
                if (i >= 0) {
                    val data = requireNotNull(decoder.getInputBuffer(i))
                    data.clear()
                    val n = extractor.readSampleData(data, 0)
                    endInput = n < 0
                    decoder.queueInputBuffer(i, 0, n.coerceAtLeast(0), extractor.sampleTime.coerceAtLeast(0),
                        if (endInput) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                    if (!endInput) extractor.advance()
                }
            }
            val i = decoder.dequeueOutputBuffer(info, 10_000)
            if (i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) setFormat(decoder.outputFormat)
            if (i >= 0) {
                endOutput = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                if (info.size > 0) {
                    index = i
                    pcm = requireNotNull(decoder.getOutputBuffer(i)).order(ByteOrder.LITTLE_ENDIAN)
                    pcm.position(info.offset).limit(info.offset + info.size)
                    return true
                }
                decoder.releaseOutputBuffer(i, false)
            }
        }
        return false
    }

    private fun monoFrame(): Boolean {
        while (!pcm.hasRemaining()) if (!nextBuffer()) return false
        var sum = 0.0
        repeat(channels) {
            sum += when (encoding) {
                AudioFormat.ENCODING_PCM_8BIT -> ((pcm.get().toInt() and 255) - 128) / 128.0
                AudioFormat.ENCODING_PCM_16BIT -> pcm.short / 32768.0
                AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                    val low = pcm.get().toInt() and 255
                    val mid = pcm.get().toInt() and 255
                    (low or (mid shl 8) or (pcm.get().toInt() shl 16)) / 8388608.0
                }
                AudioFormat.ENCODING_PCM_32BIT -> pcm.int / 2147483648.0
                AudioFormat.ENCODING_PCM_FLOAT -> pcm.float.toDouble()
                else -> error("Unsupported PCM encoding $encoding")
            }
        }
        frame = (sum / channels).toFloat()
        inputTicks = 16000
        return true
    }

    override fun read(destination: FloatArray): Int {
        var written = 0
        while (written < destination.size) {
            if (inputTicks == 0 && !monoFrame()) {
                if (outputTicks > 0) destination[written++] = (area / outputTicks).toFloat()
                outputTicks = 0
                break
            }
            val ticks = minOf(inputTicks, rate - outputTicks)
            area += frame.toDouble() * ticks
            inputTicks -= ticks
            outputTicks += ticks
            if (outputTicks == rate) {
                destination[written++] = (area / rate).toFloat()
                outputTicks = 0
                area = 0.0
            }
        }
        return written
    }

    override fun close() {
        try { codec?.release() } finally { extractor.release() }
    }
}
