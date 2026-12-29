package io.github.johnrocky.followcrop

import android.content.ContentValues
import android.content.Context
import android.graphics.Matrix
import android.net.Uri
import android.os.Environment
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import androidx.media3.common.Effect
import androidx.media3.common.MediaItem
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.MatrixTransformation
import androidx.media3.effect.Presentation
import androidx.media3.transformer.Composition
import androidx.media3.transformer.DefaultEncoderFactory
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.EditedMediaItemSequence
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.ProgressHolder
import androidx.media3.transformer.Transformer
import androidx.media3.transformer.VideoEncoderSettings
import java.io.File
import kotlin.math.roundToInt

@UnstableApi
private class TallCrop(private val path: CropPath, val durationUs: Long) : MatrixTransformation {
    override fun configure(inputWidth: Int, inputHeight: Int) =
        Size((inputWidth * path.crop).roundToInt().coerceAtLeast(1), inputHeight)

    override fun getMatrix(presentationTimeUs: Long): Matrix {
        val left = path.leftAt(presentationTimeUs.coerceAtLeast(0) % durationUs)
        val centre = 2 * left + path.crop - 1
        return Matrix().apply {
            postTranslate(-centre.toFloat(), 0f)
            postScale(1f / path.crop.toFloat(), 1f)
        }
    }
}

@UnstableApi
class TallVideo(
    uri: Uri, fromUs: Long, toUs: Long, crop: Double, samples: List<Sample>,
    val frames: Int, val found: Int, private val hasAudio: Boolean
) {
    val durationUs = toUs - fromUs
    private val clip = MediaItem.ClippingConfiguration.Builder()
        .setStartPositionUs(fromUs).setEndPositionUs(toUs).build()
    val item: MediaItem = MediaItem.Builder().setUri(uri).setClippingConfiguration(clip).build()
    private val path = finalPath(samples.map { it.copy(timeUs = it.timeUs - fromUs) },
        crop, 0, durationUs, 30)

    // Presentation keeps a mutable matrix. Give each GL context its own instance.
    fun effects(): List<Effect> = listOf(
        TallCrop(path, durationUs),
        Presentation.createForWidthAndHeight(1080, 1920, Presentation.LAYOUT_STRETCH_TO_FIT)
    )

    fun composition(): Composition {
        val edited = EditedMediaItem.Builder(item)
            .setEffects(Effects(emptyList(), effects())).build()
        val sequence = if (hasAudio) EditedMediaItemSequence.withAudioAndVideoFrom(listOf(edited))
            else EditedMediaItemSequence.withVideoFrom(listOf(edited))
        return Composition.Builder(sequence)
            .setHdrMode(Composition.HDR_MODE_TONE_MAP_HDR_TO_SDR_USING_OPEN_GL)
            .build()
    }
}

@UnstableApi
class Save(
    private val context: Context,
    private val video: TallVideo,
    private val progress: (Int) -> Unit,
    private val finished: (Uri?) -> Unit
) : Transformer.Listener {
    private val thread = HandlerThread("Save tall video").apply { start() }
    private val worker = Handler(thread.looper)
    private val started = SystemClock.elapsedRealtime()
    private val holder = ProgressHolder()
    private var transformer: Transformer? = null
    private var file: File? = null
    @Volatile private var cancelled = false

    fun start() {
        worker.post {
            try {
                val output = File.createTempFile("follow-", ".mp4", context.cacheDir)
                file = output
                val settings = VideoEncoderSettings.Builder().setBitrate(12_000_000).build()
                val encoder = DefaultEncoderFactory.Builder(context)
                    .setRequestedVideoEncoderSettings(settings)
                    .setEnableFormatFallback(false).build()
                val writer = Transformer.Builder(context)
                    .setUsePlatformDiagnostics(false)
                    .setVideoMimeType(MimeTypes.VIDEO_H264)
                    .setPortraitEncodingEnabled(true)
                    .setEncoderFactory(encoder)
                    .addListener(this)
                    .build()
                transformer = writer
                writer.start(video.composition(), output.absolutePath)
                poll()
            } catch (e: Exception) {
                Log.e(TAG, "Starting export", e)
                close(null)
            }
        }
    }

    private fun poll() {
        if (cancelled) return
        if (transformer?.getProgress(holder) == Transformer.PROGRESS_STATE_AVAILABLE) {
            progress(holder.progress.coerceIn(0, 99))
        }
        worker.postDelayed({ poll() }, 100)
    }

    override fun onCompleted(composition: Composition, exportResult: ExportResult) {
        var saved: Uri? = null
        try {
            progress(99)
            val output = checkNotNull(file)
            saved = publish(output)
            if (saved != null) {
                val ms = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "saved ${exportResult.width}x${exportResult.height}, " +
                    "${exportResult.approximateDurationMs} ms of video in $ms ms, ${output.length()} bytes")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Publishing video", e)
        } finally {
            close(saved)
        }
    }

    override fun onError(composition: Composition, exportResult: ExportResult, exportException: ExportException) {
        Log.e(TAG, "Exporting video", exportException)
        close(null)
    }

    private fun publish(output: File): Uri? {
        val store = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "Follow Crop ${System.currentTimeMillis()}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/Follow Crop")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val uri = checkNotNull(store.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values))
        var published = false
        try {
            checkNotNull(store.openOutputStream(uri)).use { dest ->
                output.inputStream().use { source ->
                    val buffer = ByteArray(256 * 1024)
                    while (!cancelled) {
                        val count = source.read(buffer)
                        if (count < 0) break
                        dest.write(buffer, 0, count)
                    }
                }
            }
            if (cancelled) return null
            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            check(store.update(uri, values, null, null) == 1)
            published = true
            return uri
        } finally {
            if (!published) store.delete(uri, null, null)
        }
    }

    fun cancel() {
        cancelled = true
        worker.post {
            try {
                transformer?.cancel()
            } catch (e: Exception) {
                Log.e(TAG, "Cancelling export", e)
            } finally {
                close(null)
            }
        }
    }

    private fun close(uri: Uri?) {
        worker.removeCallbacksAndMessages(null)
        file?.delete()
        thread.quitSafely()
        if (!cancelled) finished(uri)
    }
}
