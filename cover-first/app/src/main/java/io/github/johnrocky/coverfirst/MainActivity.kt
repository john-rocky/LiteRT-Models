package io.github.johnrocky.coverfirst

import android.animation.ValueAnimator
import android.content.ClipData
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.WindowInsets
import android.widget.Button
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import androidx.core.view.WindowCompat
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var engine: CoverEngine
    private lateinit var action: Button
    private lateinit var status: TextView
    private lateinit var welcome: View
    private lateinit var picture: ScreenshotView
    private var image: android.graphics.Bitmap? = null
    private var selection: CoverSelection? = null
    private var requested = false
    private var pressedAt = 0L
    private var noText = false
    private var ready = false
    private var generation = 0
    private val picker = registerForActivityResult(PickVisualMedia()) { uri ->
        if (uri != null) open(uri)
    }
    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = home()
    }
    private val review = Runnable { status.setText(R.string.review) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // The list of recent apps would show the picture before it is covered.
        if (Build.VERSION.SDK_INT >= 33) setRecentsScreenshotEnabled(false)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)
        findViewById<View>(R.id.root).setOnApplyWindowInsetsListener { view, insets ->
            val safe = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            view.setPadding(safe.left, safe.top, safe.right, safe.bottom)
            insets
        }
        welcome = findViewById(R.id.welcome)
        picture = findViewById(R.id.screenshot)
        status = findViewById(R.id.status)
        action = findViewById(R.id.action)
        onBackPressedDispatcher.addCallback(this, back)
        picture.onWord = { x, y ->
            selection?.let {
                status.removeCallbacks(review)
                review.run()
                it.tap(x, y)
                picture.show(it.bars().map { bar -> bar.box })
            }
        }
        engine = CoverEngine.take(applicationContext)
        action.isEnabled = false
        engine.prepare({ status.setText(R.string.setting_up) }) { result ->
            result.onSuccess {
                ready = true
                engine.warm { warmed ->
                    warmed.onFailure {
                        Log.e("CoverFirst", "Model loading failed", it)
                        generation++
                        action.isEnabled = false
                        status.setText(R.string.setup_error)
                    }
                }
                // A picture picked while the app was being restored is already on its way.
                if (generation == 0) home()
                // An activity that is restored has handled its intent before.
                if (savedInstanceState == null) receive(intent)
            }.onFailure {
                Log.e("CoverFirst", "Model setup failed", it)
                status.setText(R.string.setup_error)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (ready) receive(intent)
    }

    /** Opens what another app shares. Coming back by the app's icon leaves an open picture alone. */
    private fun receive(intent: Intent) {
        // For tests over a cable: this entry asks for a permission that adb has and other apps do not get.
        val run = intent.getStringExtra("run").takeIf { intent.component?.shortClassName == ".FromComputer" }
        val folder = File(getExternalFilesDir(null) ?: filesDir, "inputs")
        if (run != null) folder.mkdirs()
        if (run?.startsWith("open:") == true) {
            open(Uri.fromFile(File(folder, File(run.removePrefix("open:")).name)))
        } else if (run == "dir:inputs") {
            home(R.string.running)
            action.isEnabled = false
            val id = generation
            engine.runInputs(folder) {
                if (generation == id) home(if (it.isSuccess) R.string.finished else R.string.run_error)
            }
        } else if (intent.action == Intent.ACTION_SEND && intent.type?.startsWith("image/") == true) {
            val uri = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                ?: intent.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.uri
            if (uri?.scheme == "content") open(uri) else home(R.string.read_error)
        }
    }

    private fun home(message: Int = 0) {
        generation++
        back.isEnabled = false
        status.removeCallbacks(review)
        status.minLines = 1
        status.text = if (message == 0) "" else getString(message)
        picture.display(null)
        picture.visibility = View.GONE
        welcome.visibility = View.VISIBLE
        image = null
        selection = null
        requested = false
        action.setText(R.string.choose)
        action.isEnabled = true
        action.setOnClickListener { picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }
    }

    private fun open(uri: Uri) {
        home(R.string.opening)
        val id = generation
        back.isEnabled = true
        action.isEnabled = false
        engine.open(uri, { original, display ->
            if (id == generation) {
                image = original
                welcome.visibility = View.GONE
                picture.display(display, original.width, original.height)
                picture.visibility = View.VISIBLE
                picture.isEnabled = false
                status.minLines = 2
                status.text = ""
                action.setText(R.string.cover)
                action.isEnabled = true
                action.setOnClickListener {
                    requested = true
                    pressedAt = SystemClock.uptimeMillis()
                    action.isEnabled = false
                    status.setText(R.string.reading)
                    revealWhenReady()
                }
            }
        }) { result ->
            if (id == generation) result.onSuccess {
                selection = it.selection
                noText = it.text.isBlank()
                revealWhenReady()
            }.onFailure {
                Log.e("CoverFirst", "Reading failed: ${it.javaClass.simpleName}")
                home(if (it is TooLong) R.string.too_long else R.string.read_error)
            }
        }
    }

    private fun revealWhenReady() {
        val current = selection ?: return
        if (!requested) return
        status.setText(R.string.covering)
        val boxes = current.bars().map { it.box }
        Log.i("CoverFirst", "${boxes.size} bars, the first ${SystemClock.uptimeMillis() - pressedAt} ms after the press")
        picture.reveal(boxes) {
            status.text = when (countText(boxes.size)) {
                CountText.NONE -> getString(if (noText) R.string.no_text else R.string.nothing)
                CountText.ONE -> getString(R.string.one)
                CountText.MANY -> getString(R.string.many, boxes.size)
            }
            if (boxes.isEmpty() && !noText) status.postDelayed(review, 1600)
            action.setText(R.string.share)
            action.isEnabled = true
            picture.isEnabled = true
            action.setOnClickListener { share(current) }
            // Without animations the look is over at once, and the count still needs its time.
            if (boxes.isNotEmpty()) picture.peek { status.postDelayed(review, if (ValueAnimator.areAnimatorsEnabled()) 500 else 1600) }
        }
    }

    private fun share(current: CoverSelection) {
        val original = image ?: return
        val id = generation
        Log.i("CoverFirst", "Share pressed, the bars on the screen at ${picture.barAlpha} of 255")
        picture.solid()
        status.removeCallbacks(review)
        status.setText(R.string.saving)
        picture.isEnabled = false
        action.isEnabled = false
        engine.share(original, current.bars().map { it.box }) { result ->
            if (id != generation) return@share
            picture.isEnabled = true
            action.isEnabled = true
            status.setText(R.string.review)
            result.mapCatching { file ->
                val uri = FileProvider.getUriForFile(this, "$packageName.shared", file)
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "image/png"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    clipData = ClipData.newUri(contentResolver, getString(R.string.app_name), uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(send, null))
            }.onFailure { status.setText(R.string.share_error) }
        }
    }

    override fun onPause() {
        picture.solid()
        if (picture.isEnabled && selection != null && !noText) review.run()
        super.onPause()
    }

    override fun onDestroy() {
        generation++ // Answers that are still on their way belong to a screen that is gone.
        status.removeCallbacks(review)
        picture.display(null)
        image = null
        engine.release()
        super.onDestroy()
    }
}
