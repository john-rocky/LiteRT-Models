package com.liveness

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors

private const val TAG = "Liveness"
private const val FACE_HINT = "Fit your face inside the box."

internal data class CropSquare(val left: Int, val top: Int, val side: Int)

internal fun centerSquareCrop(width: Int, height: Int): CropSquare {
    val side = minOf(width, height)
    return CropSquare((width - side) / 2, (height - side) / 2, side)
}

class MainActivity : ComponentActivity() {

    private var detector: LivenessDetector? = null
    private var pipeline: RealtimeCameraPipeline? = null
    private val backgroundExecutor = Executors.newSingleThreadExecutor()

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: LivenessOverlayView
    private lateinit var statusText: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val launcher = registerForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted -> if (granted) initUi() }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) initUi() else launcher.launch(Manifest.permission.CAMERA)
    }

    private fun initUi() {
        val root = FrameLayout(this)
        previewView = PreviewView(this)
        overlayView = LivenessOverlayView(this)
        statusText = TextView(this).apply {
            setTextColor(0xFFFFFFFF.toInt()); setShadowLayer(4f, 0f, 0f, 0xFF000000.toInt())
            textSize = 16f; setPadding(24, 48, 24, 0); text = "Loading Liveness (GPU)..."
        }
        root.addView(previewView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        root.addView(overlayView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        root.addView(statusText, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP))
        setContentView(root)
        loadModel(); startCamera()
    }

    private fun loadModel() {
        backgroundExecutor.execute {
            try {
                detector = LivenessDetector(this)
                statusText.post { statusText.text = "Liveness GPU ready — $FACE_HINT" }
                pipeline?.enabled = true
            } catch (e: Exception) {
                Log.e(TAG, "Load failed: ${e.message}", e)
                statusText.post { statusText.text = "Load failed: ${e.message}" }
            }
        }
    }

    private fun startCamera() {
        pipeline = RealtimeCameraPipeline(activity = this, previewView = previewView) { bmp ->
            runInference(bmp)
        }.also { it.enabled = false; it.start(this) }
    }

    private fun runInference(bmp: Bitmap) {
        val d = detector ?: return
        val square = centerSquareCrop(bmp.width, bmp.height)
        val crop = Bitmap.createBitmap(bmp, square.left, square.top, square.side, square.side)
        val (isLive, score, ms) = d.detect(crop)
        if (crop !== bmp) crop.recycle()
        overlayView.post { overlayView.setResult(isLive, score) }
        val fps = pipeline?.fps ?: 0
        statusText.post {
            statusText.text = "Liveness GPU  |  $fps FPS  |  ${ms}ms  |  ${if (isLive) "LIVE" else "SPOOF"}\n$FACE_HINT"
        }
    }

    override fun onDestroy() {
        super.onDestroy(); pipeline?.close(); backgroundExecutor.shutdown(); detector?.close()
    }
}
