package com.voiceisolator

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import com.voiceisolator.host.Audio
import java.nio.ByteOrder

/** CMGAN extractor/codec loop with format-aware mono mixing and publisher resampling. */
object AudioDecoder {
    fun decode(ctx: Context, uri: Uri): FloatArray {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(ctx, uri, null)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("No audio track in recording")
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            check(format.getLong(MediaFormat.KEY_DURATION, 0L) <= Audio.maxSeconds * 1_000_000L) {
                Audio.durationError
            }
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val codec = MediaCodec.createDecoderByType(mime)
            try {
                codec.configure(format, null, null, 0)
                codec.start()
                var rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                var encoding = format.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                var inputEnded = false
                var frames = 0L
                val chunks = ArrayList<FloatArray>()
                val info = MediaCodec.BufferInfo()
                while (true) {
                    if (!inputEnded) {
                        val i = codec.dequeueInputBuffer(10000)
                        if (i >= 0) {
                            val size = extractor.readSampleData(codec.getInputBuffer(i)!!, 0)
                            inputEnded = size < 0
                            codec.queueInputBuffer(i, 0, size.coerceAtLeast(0), if (inputEnded) 0 else extractor.sampleTime,
                                if (inputEnded) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                            if (!inputEnded) extractor.advance()
                        }
                    }
                    val i = codec.dequeueOutputBuffer(info, 10000)
                    if (i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        val f = codec.outputFormat
                        rate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        encoding = f.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                    } else if (i >= 0) {
                        if (info.size > 0) {
                            val b = codec.getOutputBuffer(i)!!.order(ByteOrder.LITTLE_ENDIAN)
                            b.position(info.offset)
                            val bytes = when (encoding) {
                                AudioFormat.ENCODING_PCM_8BIT -> 1
                                AudioFormat.ENCODING_PCM_16BIT -> 2
                                AudioFormat.ENCODING_PCM_24BIT_PACKED -> 3
                                AudioFormat.ENCODING_PCM_FLOAT, AudioFormat.ENCODING_PCM_32BIT -> 4
                                else -> error("Unsupported decoded PCM encoding $encoding")
                            }
                            frames += info.size / bytes / channels
                            Audio.checkDuration(frames, rate)
                            val samples = FloatArray(info.size / bytes) {
                                when (encoding) {
                                    AudioFormat.ENCODING_PCM_FLOAT -> b.float
                                    AudioFormat.ENCODING_PCM_32BIT -> b.int / 2147483648f
                                    AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                                        val lo = b.get().toInt() and 255
                                        val mid = b.get().toInt() and 255
                                        (lo + (mid shl 8) + (b.get().toInt() shl 16)) / 8388608f
                                    }
                                    AudioFormat.ENCODING_PCM_8BIT -> ((b.get().toInt() and 255) - 128) / 128f
                                    else -> b.short / 32768f
                                }
                            }
                            chunks.add(Audio.mix(samples, channels))
                        }
                        codec.releaseOutputBuffer(i, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                    }
                }
                val mono = FloatArray(chunks.sumOf { it.size })
                var offset = 0
                for (chunk in chunks) { chunk.copyInto(mono, offset); offset += chunk.size }
                return Audio.resample(mono, rate)
            } finally { codec.release() }
        } finally { extractor.release() }
    }
}
