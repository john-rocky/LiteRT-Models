package com.johnrocky.askphoto

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.view.WindowInsets
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.view.WindowCompat
import androidx.core.widget.doAfterTextChanged
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private lateinit var model: AskPhotoViewModel
    private lateinit var photoButton: View
    private lateinit var photo: ImageView
    private lateinit var question: EditText
    private lateinit var ask: Button
    private lateinit var modelButton: Button
    private lateinit var progress: ProgressBar
    private lateinit var status: TextView
    private lateinit var answer: TextView
    private lateinit var timing: TextView

    private var renderedPhoto: Bitmap? = null
    private var restoringQuestion = false

    private val pickPhoto = registerForActivityResult(
        object : ActivityResultContracts.PickVisualMedia() {
            override fun createIntent(context: Context, input: PickVisualMediaRequest): Intent =
                super.createIntent(context, input).putExtra(Intent.EXTRA_LOCAL_ONLY, true)
        },
    ) { uri -> if (uri != null) model.pickPhoto(uri) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        model = ViewModelProvider(this)[AskPhotoViewModel::class.java]
        setContentView(R.layout.activity_main)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        findViewById<View>(R.id.screen).setOnApplyWindowInsetsListener { view, insets ->
            val padding = insets.getInsets(WindowInsets.Type.systemBars() or
                WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
            view.setPadding(padding.left, padding.top, padding.right, padding.bottom)
            insets
        }
        photoButton = findViewById(R.id.photo_button)
        photo = findViewById(R.id.photo)
        question = findViewById(R.id.question)
        ask = findViewById(R.id.ask)
        modelButton = findViewById(R.id.model_button)
        progress = findViewById(R.id.progress)
        status = findViewById(R.id.status)
        answer = findViewById(R.id.answer)
        timing = findViewById(R.id.timing)

        photoButton.setOnClickListener {
            try {
                pickPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            } catch (_: ActivityNotFoundException) {
                model.photoPickerFailed()
            }
        }
        question.doAfterTextChanged {
            if (!restoringQuestion) model.updateQuestion(it?.toString().orEmpty())
        }
        ask.setOnClickListener {
            val startedAt = SystemClock.elapsedRealtime()
            model.ask(startedAt)
            getSystemService(InputMethodManager::class.java)
                .hideSoftInputFromWindow(question.windowToken, 0)
            question.clearFocus()
        }
        modelButton.setOnClickListener { model.onModelButton() }

        model.start(intent.toRequest())
        render(model.state.value)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) { model.state.collect(::render) }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val request = intent.toRequest()
        if (request.autostart || request.question != null || request.image != null) {
            model.applyLaunch(request)
        }
    }

    private fun render(screen: Screen) {
        if (screen.photo?.preview !== renderedPhoto) {
            renderedPhoto = screen.photo?.preview
            photo.setImageBitmap(renderedPhoto)
            photoButton.contentDescription = screen.photo?.let { getString(R.string.photo_description, it.name) }
                ?: getString(R.string.choose_photo)
        }
        if (question.text.toString() != screen.question) {
            restoringQuestion = true
            question.setText(screen.question)
            question.setSelection(question.text.length)
            restoringQuestion = false
        }
        photoButton.isEnabled = !screen.openingPhoto && !screen.answering
        question.isEnabled = !screen.answering
        ask.isEnabled = screen.canAsk

        val action = when (screen.model) {
            ModelStage.MISSING -> R.string.download_model
            ModelStage.LOAD_FAILED -> R.string.retry_load
            else -> null
        }
        modelButton.visibility = if (action != null) View.VISIBLE else View.GONE
        if (action != null) modelButton.setText(action)
        val downloading = screen.model == ModelStage.DOWNLOADING
        progress.visibility = if (downloading) View.VISIBLE else View.GONE
        if (downloading) progress.progress = screen.progress

        val notices = listOfNotNull(
            screen.modelError ?: when (screen.model) {
                ModelStage.CHECKING -> Notice(R.string.checking_model)
                ModelStage.DOWNLOADING -> Notice(R.string.downloading_model, screen.progress.toString())
                ModelStage.LOADING -> Notice(R.string.loading_model)
                else -> null
            },
            screen.photoError ?: if (screen.openingPhoto) Notice(R.string.opening_photo) else null,
            screen.answerError ?: if (screen.answering && screen.answer.isEmpty()) Notice(R.string.answering) else null,
        )
        status.setTextColor(getColor(if (notices.any { it.isError }) R.color.error else R.color.muted))
        status.showText(notices.joinToString("\n") { notice ->
            val detail = notice.detail
            if (detail == null) getString(notice.resource) else getString(notice.resource, detail)
        })
        if (answer.tag != screen.answer) {
            answer.tag = screen.answer
            answer.text = boldMarkdown(screen.answer)
            answer.visibility = if (screen.answer.isEmpty()) View.GONE else View.VISIBLE
        }
        timing.showText(screen.timing.orEmpty())
    }

    private fun TextView.showText(value: String) {
        if (text.toString() != value) text = value
        visibility = if (value.isEmpty()) View.GONE else View.VISIBLE
    }

    private fun Intent.toRequest() = LaunchRequest(
        getStringExtra("question"),
        getStringExtra("image"),
        getBooleanExtra("autostart", false),
    )
}
