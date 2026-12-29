package io.github.johnrocky.followcrop

import android.content.ContentValues
import android.content.Context
import android.graphics.Matrix
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Handler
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
class TallVideo(uri: Uri, val clip: Clip) {
    val frames = clip.frames
    val found = clip.found
    val durationUs = clip.toUs - clip.fromUs
    private val range = MediaItem.ClippingConfiguration.Builder()
        .setStartPositionUs(clip.fromUs).setEndPositionUs(clip.toUs).build()
    val item: MediaItem = MediaItem.Builder().setUri(uri).setClippingConfiguration(range).build()
    private val path = finalPath(clip.samples.map { it.copy(timeUs = it.timeUs - clip.fromUs) },
        clip.crop, 0, durationUs, 30)

    // Presentation keeps a mutable matrix. Give each GL context its own instance.
    fun effects(): List<Effect> = listOf(
        TallCrop(path, durationUs),
        Presentation.createForWidthAndHeight(1080, 1920, Presentation.LAYOUT_STRETCH_TO_FIT)
    )

    fun composition(withSound: Boolean): Composition {
        val edited = EditedMediaItem.Builder(item)
            .setEffects(Effects(emptyList(), effects())).build()
        val sequence = if (withSound) EditedMediaItemSequence.withAudioAndVideoFrom(listOf(edited))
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
    private val request: Session,
    private val recovery: Recovery,
    private val progress: (Int) -> Unit,
    private val finished: (Session, Boolean) -> Unit
) : Transformer.Listener {
    private val worker = Handler(exportWorker.looper)
    private val started = SystemClock.elapsedRealtime()
    private val holder = ProgressHolder()
    private var transformer: Transformer? = null
    private var file: File? = null
    @Volatile var encoding = false
        private set
    private val publication = Publication(checkNotNull(request.export))

    fun start() {
        worker.post {
            if (publication.stopped) return@post close()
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
                writer.start(video.composition(request.withSound), output.absolutePath)
                encoding = transformer != null
                poll()
            } catch (e: Exception) {
                Log.e(TAG, "Starting export", e)
                close(request.transformFailure(e))
            }
        }
    }

    private fun poll() {
        if (publication.stopped || !encoding) return
        try {
            if (transformer?.getProgress(holder) == Transformer.PROGRESS_STATE_AVAILABLE) {
                progress(holder.progress.coerceIn(0, 99))
            }
        } catch (e: Exception) {
            Log.e(TAG, "Reading export progress", e)
            return
        }
        worker.postDelayed({ poll() }, 100)
    }

    override fun onCompleted(composition: Composition, exportResult: ExportResult) {
        if (transformer == null) return
        if (publication.stopped) return close()
        encoding = false
        var failure: Failure? = null
        try {
            progress(99)
            val output = checkNotNull(file)
            failure = request.publishChecked({ trackTypes(output) }, { output.hasAudioSamples() }) {
                if (publish(output) != null) {
                    val ms = SystemClock.elapsedRealtime() - started
                    Log.i(TAG, "saved ${exportResult.width}x${exportResult.height}, " +
                        "${exportResult.approximateDurationMs} ms of video in $ms ms, ${output.length()} bytes")
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Publishing video", e)
            failure = Failure(Problem.SAVE, e.toString().take(1500))
        } finally {
            close(failure)
        }
    }

    override fun onError(composition: Composition, exportResult: ExportResult, exportException: ExportException) {
        Log.e(TAG, "Exporting video", exportException)
        close(request.transformFailure(exportException))
    }

    private fun trackTypes(output: File): List<String?> {
        val tracks = MediaExtractor()
        try {
            tracks.setDataSource(output.absolutePath)
            return (0 until tracks.trackCount).map {
                tracks.getTrackFormat(it).getString(MediaFormat.KEY_MIME)
            }
        } finally {
            tracks.release()
        }
    }

    private fun publish(output: File): Uri? {
        val store = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, request.displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, MOVIES)
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val uri = checkNotNull(store.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values))
        val published = request.publishPending(publication, uri.toString(),
            record = { recovery.write(it) },
            copyMovie = { copyMovie(output, uri) },
            update = {
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                store.update(uri, values, null, null) == 1
            },
            removeIfPending = {
                if (store.delete(uri, "${MediaStore.Video.Media.IS_PENDING}=1", null) != 1) {
                    Log.e(TAG, "Pending movie not removed")
                }
            }
        )
        return uri.takeIf { published }
    }

    private fun copyMovie(output: File, uri: Uri) {
        checkNotNull(context.contentResolver.openOutputStream(uri)).use { dest ->
            output.inputStream().use { source ->
                val buffer = ByteArray(256 * 1024)
                while (!publication.stopped) {
                    val count = source.read(buffer)
                    if (count < 0) break
                    dest.write(buffer, 0, count)
                }
            }
        }
    }

    fun cancel() {
        if (!publication.stop()) return
        worker.post {
            try {
                transformer?.cancel()
            } catch (e: Exception) {
                Log.e(TAG, "Cancelling export", e)
            } finally {
                close()
            }
        }
    }

    private fun close(failure: Failure? = null) {
        val outcome = publication.finish(failure) ?: return
        encoding = false
        transformer = null
        worker.removeCallbacksAndMessages(null)
        try {
            if (file?.delete() == false) Log.e(TAG, "Temporary movie not removed")
        } catch (e: Exception) {
            Log.e(TAG, "Removing temporary movie", e)
        }
        val terminal = request.terminal(outcome)
        finished(terminal, recovery.write(terminal))
    }
}
