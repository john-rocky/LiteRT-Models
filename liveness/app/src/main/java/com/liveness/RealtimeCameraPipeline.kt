package com.liveness

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnAttach
import androidx.core.view.doOnLayout
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Reusable two-thread realtime camera + ML inference pipeline.
 *
 * Architecture:
 *   Camera thread:    proxyToBitmap → frameChannel
 *   Inference thread: poll frame → onFrame callback → return bitmap to free pool
 *
 * Benefits over single-threaded pipeline:
 *   - bmp conversion is hidden behind GPU inference time
 *   - Always processes the latest available frame (drops stale ones)
 *   - Bitmap pool eliminates per-frame allocation
 *
 * Usage:
 *   val pipeline = RealtimeCameraPipeline(activity, previewView) { bmp ->
 *       val results = detector.detect(bmp)
 *       runOnUiThread { overlayView.setResults(results, bmp.width, bmp.height) }
 *   }
 *   pipeline.start(this)  // call from onCreate
 *   // ...
 *   pipeline.close()  // call from onDestroy
 *
 * The [onFrame] callback runs on the inference thread. Post UI updates with
 * `runOnUiThread { ... }` or `view.post { ... }`.
 *
 * To gate inference (e.g. while loading models), set [enabled] to false.
 */
class RealtimeCameraPipeline(
    private val activity: androidx.activity.ComponentActivity,
    private val previewView: PreviewView? = null,
    private val analysisResolution: Size = Size(384, 288),
    private val previewResolution: Size = Size(640, 480),
    private val cameraSelector: CameraSelector = CameraSelector.DEFAULT_BACK_CAMERA,
    private val onFrame: (Bitmap) -> Unit,
) : AutoCloseable {

    companion object {
        private const val TAG = "CameraPipeline"
    }

    @Volatile
    var enabled: Boolean = true

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val inferenceExecutor = Executors.newSingleThreadExecutor()

    private val freePool = ArrayBlockingQueue<Bitmap>(2)
    private val frameChannel = ArrayBlockingQueue<Bitmap>(1)

    @Volatile
    private var inferenceRunning = false

    // Camera-thread local state
    private val mat = Matrix()
    private val pnt = Paint(Paint.FILTER_BITMAP_FLAG)
    private val frameCanvas = Canvas()
    private val cropDestination = Rect()
    private var srcBitmap: Bitmap? = null
    private var poolInitialized = false

    // FPS tracking (inference thread → main thread reads)
    @Volatile
    var fps: Int = 0
        private set
    private var frameCount = 0
    private var lastFpsTime = System.currentTimeMillis()

    /**
     * Start the camera pipeline. Call from onCreate after layout is ready.
     * The inference loop starts immediately and runs until [close].
     */
    fun start(lifecycleOwner: LifecycleOwner) {
        startInferenceLoop()
        if (previewView == null) {
            bindCamera(lifecycleOwner)
        } else {
            previewView.doOnAttach {
                previewView.doOnLayout { if (inferenceRunning) bindCamera(lifecycleOwner) }
            }
        }
    }

    private fun startInferenceLoop() {
        inferenceRunning = true
        inferenceExecutor.execute {
            while (inferenceRunning) {
                val bmp = try {
                    frameChannel.poll(100, TimeUnit.MILLISECONDS)
                } catch (e: InterruptedException) {
                    break
                } ?: continue

                try {
                    if (bmp.isRecycled) continue
                    onFrame(bmp)

                    frameCount++
                    val now = System.currentTimeMillis()
                    if (now - lastFpsTime >= 1000) {
                        fps = frameCount
                        frameCount = 0
                        lastFpsTime = now
                    }
                } catch (e: Throwable) {
                    Log.e(TAG, "Inference error: ${e.message}", e)
                } finally {
                    if (!bmp.isRecycled) freePool.offer(bmp)
                }
            }
        }
    }

    private fun bindCamera(lifecycleOwner: LifecycleOwner) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(activity)
        cameraProviderFuture.addListener({
            if (!inferenceRunning) return@addListener
            val cameraProvider = cameraProviderFuture.get()

            @Suppress("DEPRECATION")
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(analysisResolution)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(cameraExecutor) { proxy ->
                if (!enabled) {
                    proxy.close()
                    return@setAnalyzer
                }
                try {
                    handleProxy(proxy)
                } catch (e: Throwable) {
                    Log.e(TAG, "Camera thread error: ${e.message}", e)
                    try { proxy.close() } catch (_: Exception) {}
                }
            }

            if (previewView != null) {
                val viewPort = previewView.viewPort ?: return@addListener
                @Suppress("DEPRECATION")
                val preview = Preview.Builder()
                    .setTargetResolution(previewResolution)
                    .build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                val group = UseCaseGroup.Builder()
                    .setViewPort(viewPort)
                    .addUseCase(preview)
                    .addUseCase(analysis)
                    .build()
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, group)
            } else {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, analysis)
            }
        }, ContextCompat.getMainExecutor(activity))
    }

    private fun handleProxy(proxy: ImageProxy) {
        val crop = proxy.cropRect
        val rotation = proxy.imageInfo.rotationDegrees
        val swapAxes = rotation == 90 || rotation == 270
        val w = if (swapAxes) crop.height() else crop.width()
        val h = if (swapAxes) crop.width() else crop.height()
        if (!poolInitialized) {
            freePool.offer(Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888))
            freePool.offer(Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888))
            poolInitialized = true
        }

        // Get a bitmap to write to (prefer free, fall back to displacing stale)
        val pooled = freePool.poll() ?: frameChannel.poll() ?: run {
            proxy.close()
            return
        }
        val bmp = if (pooled.width == w && pooled.height == h) pooled else {
            pooled.recycle()
            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        }

        proxyToBitmapInto(proxy, crop, rotation, bmp)
        proxy.close()

        // Replace any frame currently in channel with the new (latest) one
        val displaced = frameChannel.poll()
        if (!frameChannel.offer(bmp)) {
            freePool.offer(bmp)
        }
        if (displaced != null) freePool.offer(displaced)
    }

    /**
     * Convert ImageProxy into the supplied destination bitmap (camera-thread only).
     * Draws only the viewport crop, rotating it into the upright destination.
     */
    private fun proxyToBitmapInto(proxy: ImageProxy, crop: Rect, rotation: Int, dst: Bitmap) {
        val plane = proxy.planes[0]
        val buf = plane.buffer
        val sw = proxy.width + (plane.rowStride - plane.pixelStride * proxy.width) / plane.pixelStride

        var src = srcBitmap
        if (src == null || src.width != sw || src.height != proxy.height) {
            src?.recycle()
            src = Bitmap.createBitmap(sw, proxy.height, Bitmap.Config.ARGB_8888)
            srcBitmap = src
        }
        buf.rewind()
        src.copyPixelsFromBuffer(buf)

        cropDestination.set(0, 0, crop.width(), crop.height())
        mat.reset()
        mat.postRotate(rotation.toFloat(), crop.width() / 2f, crop.height() / 2f)
        mat.postTranslate((dst.width - crop.width()) / 2f, (dst.height - crop.height()) / 2f)
        frameCanvas.setBitmap(dst)
        val state = frameCanvas.save()
        try {
            frameCanvas.concat(mat)
            frameCanvas.drawBitmap(src, crop, cropDestination, pnt)
        } finally {
            frameCanvas.restoreToCount(state)
            frameCanvas.setBitmap(null)
        }
    }

    override fun close() {
        inferenceRunning = false
        cameraExecutor.shutdown()
        inferenceExecutor.shutdown()
        srcBitmap?.recycle(); srcBitmap = null
        while (true) freePool.poll()?.recycle() ?: break
        while (true) frameChannel.poll()?.recycle() ?: break
    }
}
