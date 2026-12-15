package com.johnrocky.askphoto

import android.app.Application
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile

internal enum class ModelStage {
    CHECKING, MISSING, DOWNLOADING, LOADING, READY, LOAD_FAILED,
}

internal data class Notice(val resource: Int, val detail: String? = null, val isError: Boolean = false)

internal data class Screen(
    val question: String,
    val photo: Photo? = null,
    val openingPhoto: Boolean = false,
    val photoError: Notice? = null,
    val model: ModelStage = ModelStage.CHECKING,
    val modelError: Notice? = null,
    val progress: Int = 0,
    val answering: Boolean = false,
    val answer: String = "",
    val timing: String? = null,
    val answerError: Notice? = null,
) {
    val canAsk: Boolean
        get() = model == ModelStage.READY && photo != null && !openingPhoto &&
            !answering && question.isNotBlank()
}

internal data class LaunchRequest(val question: String?, val image: String?, val autostart: Boolean)

internal class AskPhotoViewModel(private val app: Application) : AndroidViewModel(app) {
    private val defaultQuestion = app.getString(R.string.default_question)
    private val download = ModelDownload(app.filesDir)
    private val answerer = PhotoAnswerer(app.cacheDir)
    private val screen = MutableStateFlow(Screen(question = defaultQuestion))
    val state = screen.asStateFlow()

    private var started = false
    private var photoJob: Job? = null
    private var pendingAutostart = false
    private var deferredLaunch: LaunchRequest? = null

    fun start(request: LaunchRequest) {
        if (started) return
        started = true
        applyLaunch(request)
        viewModelScope.launch { verifySavedModel() }
    }

    fun applyLaunch(request: LaunchRequest) {
        if (screen.value.answering) {
            deferredLaunch = request
            return
        }
        pendingAutostart = request.autostart
        val question = request.question ?: if (request.autostart) defaultQuestion else screen.value.question
        screen.update { it.copy(question = question, answer = "", timing = null, answerError = null) }
        val path = request.image
        if (path != null) {
            showPhoto { Photos.fromLaunch(app, path) }
        } else {
            if (screen.value.photo == null && !screen.value.openingPhoto) {
                showPhoto { Photos.example(app) }
            }
            maybeAutostart()
        }
    }

    fun updateQuestion(value: String) {
        screen.update { it.copy(question = value) }
    }

    fun pickPhoto(uri: Uri) {
        showPhoto { Photos.picked(app, uri) }
    }

    fun photoPickerFailed() {
        screen.update { it.copy(photoError = Notice(R.string.bad_photo, isError = true)) }
    }

    fun onModelButton() {
        when (screen.value.model) {
            ModelStage.MISSING -> {
                screen.update { it.copy(model = ModelStage.DOWNLOADING, modelError = null, progress = 0) }
                viewModelScope.launch {
                    try {
                        withContext(Dispatchers.IO) {
                            download.download(
                                onProgress = { percent -> screen.update { it.copy(progress = percent) } },
                                onVerifying = { screen.update { it.copy(model = ModelStage.CHECKING) } },
                            )
                        }
                    } catch (error: CancellationException) {
                        throw error
                    } catch (error: Exception) {
                        modelFailure(ModelStage.MISSING, R.string.download_failed, error)
                        return@launch
                    }
                    loadVerifiedModel()
                }
            }
            ModelStage.LOAD_FAILED -> {
                screen.update { it.copy(model = ModelStage.CHECKING, modelError = null) }
                viewModelScope.launch { verifySavedModel() }
            }
            else -> Unit
        }
    }

    fun ask(startedAt: Long, autostart: Boolean = false) {
        val request = screen.value
        val photo = request.photo ?: return
        if (!request.canAsk) return
        val question = request.question.trim()
        pendingAutostart = false
        screen.update { it.copy(answering = true, answer = "", timing = null, answerError = null) }
        viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.IO) {
                    answerer.ask(photo, question, startedAt) { text -> screen.update { it.copy(answer = text) } }
                }
                val firstMs = result.firstMs
                if (firstMs == null) {
                    screen.update { it.copy(answerError = Notice(R.string.no_answer, isError = true)) }
                } else {
                    screen.update { it.copy(timing = timingLine(firstMs, result.totalMs)) }
                }
                if (autostart) {
                    try {
                        withContext(Dispatchers.IO) { recordTake(question, photo.name, result) }
                    } catch (error: IOException) {
                        screen.update {
                            it.copy(answerError = Notice(R.string.take_failed, reason(error), isError = true))
                        }
                    }
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                screen.update { it.copy(answerError = Notice(R.string.answer_failed, reason(error), isError = true)) }
            } catch (error: LinkageError) {
                screen.update { it.copy(answerError = Notice(R.string.answer_failed, reason(error), isError = true)) }
            } finally {
                screen.update { it.copy(answering = false) }
                deferredLaunch?.let { next ->
                    deferredLaunch = null
                    applyLaunch(next)
                }
            }
        }
    }

    private fun showPhoto(decode: () -> Photo) {
        photoJob?.cancel()
        screen.update { it.copy(openingPhoto = true, photoError = null) }
        photoJob = viewModelScope.launch {
            try {
                val photo = withContext(Dispatchers.IO) { decode() }
                screen.update {
                    it.copy(photo = photo, openingPhoto = false, answer = "", timing = null, answerError = null)
                }
                maybeAutostart()
            } catch (error: CancellationException) {
                throw error
            } catch (_: Exception) {
                pendingAutostart = false
                screen.update { it.copy(openingPhoto = false, photoError = Notice(R.string.bad_photo, isError = true)) }
            }
        }
    }

    private suspend fun verifySavedModel() {
        if (!download.model.isFile) {
            screen.update { it.copy(model = ModelStage.MISSING) }
            return
        }
        try {
            withContext(Dispatchers.IO) { download.verifySaved() }
        } catch (error: CancellationException) {
            throw error
        } catch (error: IOException) {
            modelFailure(ModelStage.MISSING, R.string.download_failed, error)
            return
        }
        loadVerifiedModel()
    }

    private suspend fun loadVerifiedModel() {
        screen.update { it.copy(model = ModelStage.LOADING, modelError = null) }
        try {
            withContext(Dispatchers.IO) { answerer.load(download.model) }
            screen.update { it.copy(model = ModelStage.READY) }
            maybeAutostart()
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            modelFailure(ModelStage.LOAD_FAILED, R.string.load_failed, error)
        } catch (error: LinkageError) {
            modelFailure(ModelStage.LOAD_FAILED, R.string.load_failed, error)
        }
    }

    private fun modelFailure(stage: ModelStage, resource: Int, error: Throwable) {
        screen.update { it.copy(model = stage, modelError = Notice(resource, reason(error), isError = true)) }
    }

    private fun maybeAutostart() {
        if (pendingAutostart && screen.value.canAsk) ask(SystemClock.elapsedRealtime(), autostart = true)
    }

    private fun recordTake(question: String, image: String, answer: Answer) {
        val line = JSONObject()
            .put("question", question)
            .put("answer", answer.text)
            .put("first_token_ms", answer.firstMs ?: JSONObject.NULL)
            .put("total_ms", answer.totalMs)
            .put("device_model", Build.MODEL)
            .put("image", image)
            .toString()
        RandomAccessFile(File(app.filesDir, "take.jsonl"), "rw").use { file ->
            val end = file.length()
            file.seek(end)
            try {
                file.write("$line\n".toByteArray(Charsets.UTF_8))
            } catch (error: IOException) {
                file.setLength(end)
                throw error
            }
        }
        Log.i("AskPhotoTake", line)
    }

    private fun reason(error: Throwable): String = error.localizedMessage ?: error.javaClass.simpleName

    override fun onCleared() {
        // The ViewModel scope is cancelled at this point. Wait for native work to unwind before closing.
        CoroutineScope(Dispatchers.IO).launch {
            try {
                answerer.close()
            } catch (error: Exception) {
                Log.w("AskPhoto", "Could not close the engine", error)
            }
        }
    }
}
