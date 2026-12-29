package io.github.johnrocky.followcrop

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.masktracker.MaskTracker
import com.google.mediapipe.tasks.vision.masktracker.MaskTrackerOptions
import com.google.mediapipe.tasks.vision.masktracker.ObjectSelection
import java.nio.ByteBuffer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

const val TAG = "FollowCrop"
private const val MODEL = "edgetam_S512_m2_fp16.task"

object Follower {
    private lateinit var tracker: MaskTracker
    private var counts = IntArray(0)
    private var depths = LongArray(0)
    private var rows = IntArray(0)

    suspend fun prepare(context: Context) = withContext(Dispatchers.Default) { initialize(context) }

    @Synchronized
    private fun initialize(context: Context) {
        if (::tracker.isInitialized) return
        val start = SystemClock.elapsedRealtime()
        var delegate = Delegate.GPU
        tracker = try {
            create(context, delegate)
        } catch (e: Exception) {
            Log.e(TAG, "GPU unavailable", e)
            delegate = Delegate.CPU
            create(context, delegate)
        }
        val ms = SystemClock.elapsedRealtime() - start
        Log.i(TAG, "tracker ready in $ms ms (${delegate.name.lowercase()})")
    }

    private fun create(context: Context, device: Delegate): MaskTracker {
        val base = BaseOptions.builder().setModelAssetPath(MODEL).setDelegate(device)
        if (device == Delegate.GPU) {
            base.setDelegateOptions(
                BaseOptions.DelegateOptions.GpuOptions.builder()
                    .setSerializedModelDir(context.codeCacheDir.absolutePath)
                    .setModelToken("edgetam_S512_m2_fp16")
                    .build()
            )
        }
        val options = MaskTrackerOptions.builder()
            .setBaseOptions(base.build())
            .setRunningMode(RunningMode.VIDEO)
            .setMaskType(MaskTrackerOptions.MaskType.OBJECT_MASKS)
            .setEnableRoiTracking(true)
            .build()
        return MaskTracker.createFromOptions(context, options)
    }

    @Synchronized
    fun track(
        frame: MPImage, timeMs: Long, x: Float, y: Float, crop: Double,
        upload: (ByteBuffer, Int, Int) -> Unit
    ): Box? {
        if (timeMs == 0L) {
            tracker.reset()
            tracker.addObject(1, ObjectSelection.ofPositivePoint(x, y))
        }
        val result = tracker.trackForVideo(frame, timeMs)
        val masks = result.masks()
        try {
            val objects = result.trackedObjects()
            val i = objects.indexOfFirst { it.id() == 1 }
            val mask = masks.getOrNull(i) ?: return null
            if (objects[i].score() <= 0f) return null
            val rgba = ByteBufferExtractor.extract(mask, MPImage.IMAGE_FORMAT_RGBA)
            val box = measure(rgba, mask.width, mask.height, crop) ?: return null
            upload(rgba, mask.width, mask.height)
            return box
        } finally {
            masks.forEach { it.close() }
        }
    }

    // One look at every second pixel of the mask. One stray pixel in 2000 does not widen the subject. More must not
    // be left out: an ear or a nose is only a few pixels.
    private fun measure(rgba: ByteBuffer, width: Int, height: Int, crop: Double): Box? {
        if (counts.size != width || rows.size != height) {
            counts = IntArray(width)
            depths = LongArray(width)
            rows = IntArray(height)
        }
        counts.fill(0)
        depths.fill(0)
        rows.fill(0)
        var pixels = 0
        var sum = 0L
        val start = rgba.position()
        for (y in 0 until height step 2) {
            val row = start + 4 * y * width
            for (x in 0 until width step 2) {
                if (rgba.get(row + 4 * x).toInt() != 0) {
                    counts[x]++
                    depths[x] += y.toLong()
                    rows[y]++
                    pixels++
                    sum += x
                }
            }
        }
        if (pixels < 40) return null
        fun place(line: IntArray, part: Int): Int {
            var seen = 0
            for (i in line.indices) {
                seen += line[i]
                if (2000 * seen >= part * pixels) return i
            }
            return line.lastIndex
        }
        val x0 = place(counts, 1).toDouble() / width
        val x1 = minOf(1.0, (place(counts, 1999) + 2.0) / width)
        val centre = (sum.toDouble() / pixels + 1) / width
        val tall = (place(rows, 1999) - place(rows, 1)).toDouble()
        return Box(x0, x1, centre, lean(counts, depths, tall, x0, x1, centre, crop))
    }
}
