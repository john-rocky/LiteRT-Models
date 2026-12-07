/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.hymt3.chattranslator

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.TextWatcher
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Spinner
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
  private enum class Operation { CHECKING, LOADING, DOWNLOADING, TRANSLATING, TESTING }
  private data class Retained(val chat: ChatState, val draft: String, val take: Boolean)

  private val main = Handler(Looper.getMainLooper())
  private val pauseDownload = AtomicBoolean()
  private lateinit var translationEngine: TranslationEngine
  private var modelStore: ModelStore? = null
  private var verifiedModel: File? = null
  private var engineReady: EngineReady? = null
  private var operation: Operation? = null
  private var pendingSelfTest = false
  private val settings by lazy { getSharedPreferences("settings", MODE_PRIVATE) }
  private val clipboard by lazy { getSystemService(ClipboardManager::class.java) }
  private lateinit var screen: ChatScreen
  private var chat = ChatState()
  private val views = mutableMapOf<Bubble, ChatScreen.MessageView>()
  private val pending = ArrayDeque<Bubble>()
  private var partner = Language.CHINESE
  private var useGpu = true
  private var message = ""
    set(value) {
      field = value
      screen.message(value)
    }
  private var takeRequested = false
  private var taking = false
  private var takeBubble: Bubble? = null
  private val report get() = File(filesDir, "take.jsonl")
  private val connectivity by lazy { getSystemService(ConnectivityManager::class.java) }
  private val connectionStatus = ConnectionStatus()
  private val networkCallback = object : ConnectivityManager.NetworkCallback() {
    override fun onAvailable(network: Network) = connectionStatus.onAvailable()
    override fun onLost(network: Network) {
      connectionStatus.onLost()
      screen.connection(connectionStatus.label)
    }
    override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) =
      showConnection(capabilities)
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    val languages = TranslationPrompt.targetsFor(Language.ENGLISH)
    partner = languages.firstOrNull { it.name == settings.getString("partner", null) } ?: Language.CHINESE
    useGpu = settings.getBoolean("gpu", true)
    translationEngine = TranslationEngine(cacheDir)
    modelStore = getExternalFilesDir(null)?.let { ModelStore(File(it, "models")) }
    screen = ChatScreen(this) { text ->
      val intent = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
      startActivity(Intent.createChooser(intent, "Share translation"))
    }
    screen.showPair(partner)
    configurePicker(screen.language, languages.map { it.displayName }, languages.indexOf(partner)) { i ->
      partner = languages[i]
      settings.edit().putString("partner", partner.name).apply()
      screen.showPair(partner)
    }
    configurePicker(screen.backend, listOf("GPU", "CPU"), if (useGpu) 0 else 1) { i ->
      if (useGpu != (i == 0) && operation == null) {
        useGpu = i == 0
        settings.edit().putBoolean("gpu", useGpu).apply()
        verifiedModel?.let(::loadEngine)
      }
    }
    screen.download.setOnClickListener {
      if (operation == Operation.DOWNLOADING) {
        pauseDownload.set(true)
        message = "Pausing download…"
        refreshActions()
      } else downloadModel()
    }
    screen.verify.setOnClickListener { checkLocalModel() }
    screen.paste.setOnClickListener {
      val clip = clipboard.primaryClip
      val text = if (clip != null && clip.itemCount > 0) clip.getItemAt(0).text else null
      if (text.isNullOrBlank()) message = "Copy a message to the clipboard first."
      else receive(text.toString())
    }
    screen.input.addTextChangedListener(object : TextWatcher {
      override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
      override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
      override fun afterTextChanged(text: Editable?) = refreshActions()
    })
    screen.send.setOnClickListener { sendReply(if (taking) Language.CHINESE else partner) }
    val retained = lastNonConfigurationInstance as? Retained
    if (retained != null) {
      chat = retained.chat
      for (bubble in chat.bubbles) {
        showBubble(bubble)
        if (bubble.totalMs == null && bubble.error == null) pending.addLast(bubble)
      }
      screen.input.setText(retained.draft)
      takeRequested = retained.take
    } else acceptIntent(intent)
    checkLocalModel()
  }

  override fun onRetainNonConfigurationInstance(): Any =
    Retained(chat, screen.input.text.toString(), taking || takeRequested)

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    acceptIntent(intent)
    if ((pendingSelfTest || takeRequested) && operation == null && engineReady == null) checkLocalModel()
    dispatch()
  }

  private fun acceptIntent(intent: Intent) {
    if (intent.action == Intent.ACTION_SEND && Intent.normalizeMimeType(intent.type) == "text/plain") {
      intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.let { receive(it.toString()) }
    } else if (BuildConfig.DEBUG && intent.getBooleanExtra("autostart", false) && !taking) {
      takeRequested = true
    } else if (BuildConfig.DEBUG && intent.getBooleanExtra(AutoRun.EXTRA, false)) {
      pendingSelfTest = true
    }
  }

  private fun receive(text: String) {
    chat.incoming(text, partner)?.let { bubble ->
      showBubble(bubble)
      pending.addLast(bubble)
      dispatch()
    }
  }

  private fun showBubble(bubble: Bubble) {
    views[bubble] = screen.MessageView(bubble).also { it.update(bubble) }
  }

  private fun sendReply(language: Language) {
    val bubble = chat.outgoing(screen.input.text.toString(), language) ?: return
    getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(screen.input.windowToken, 0)
    screen.input.setText("")
    showBubble(bubble)
    if (taking) {
      takeBubble = bubble
      translate(bubble)
    } else {
      pending.addLast(bubble)
      dispatch()
    }
  }

  override fun dispatchTouchEvent(event: MotionEvent): Boolean =
    taking || super.dispatchTouchEvent(event)

  override fun onStart() {
    super.onStart()
    connectivity.registerDefaultNetworkCallback(networkCallback, main)
    showConnection(connectivity.getNetworkCapabilities(connectivity.activeNetwork))
  }

  private fun showConnection(capabilities: NetworkCapabilities?) {
    connectionStatus.onCapabilitiesChanged(
      capabilities?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) == true
    )
    screen.connection(connectionStatus.label)
  }

  override fun onStop() {
    connectivity.unregisterNetworkCallback(networkCallback)
    super.onStop()
  }

  override fun onDestroy() {
    pauseDownload.set(true)
    main.removeCallbacksAndMessages(null)
    screen.sheet.dismiss()
    WORKER.execute { translationEngine.close() }
    super.onDestroy()
  }

  private fun configurePicker(spinner: Spinner, choices: List<String>, initial: Int, select: (Int) -> Unit) {
    spinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, choices)
    spinner.setSelection(initial)
    spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
      override fun onNothingSelected(parent: AdapterView<*>?) = Unit
      override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) =
        select(position)
    }
  }

  private fun checkLocalModel() {
    val store = modelStore ?: run {
      message = "App storage is unavailable."
      refreshActions()
      return
    }
    start(Operation.CHECKING, "Checking local model…")
    WORKER.execute {
      val result = runCatching { store.openLocal() }
      onScreen {
        operation = null
        result.fold(
          onSuccess = { model ->
            verifiedModel = model
            if (model != null) loadEngine(model)
            else message = "Download the model once to translate offline."
          },
          onFailure = {
            message = modelVerificationMessage(debug = BuildConfig.DEBUG)
          },
        )
        refreshActions()
      }
    }
  }

  private fun downloadModel() {
    val store = modelStore ?: return
    pauseDownload.set(false)
    start(Operation.DOWNLOADING, "Connecting to download the model…")
    WORKER.execute {
      val result = runCatching {
        store.download(pauseDownload::get) { phase, received ->
          onScreen {
            if (!pauseDownload.get()) {
              message = when (phase) {
                ModelStore.Phase.DOWNLOADING ->
                  "Downloaded %,d of %,d bytes".format(Locale.US, received, ModelStore.MODEL.bytes)
                ModelStore.Phase.VERIFYING -> "Verifying the download…"
              }
            }
          }
        }
      }
      onScreen {
        operation = null
        result.fold(
          onSuccess = { model ->
            verifiedModel = model
            loadEngine(model)
          },
          onFailure = { error ->
            message = when {
              pauseDownload.get() -> "Download paused. Tap Download model to resume."
              error is IllegalStateException -> error.message ?: "Could not verify the model."
              else -> "Download interrupted. Tap Download model to retry."
            }
          },
        )
        refreshActions()
      }
    }
  }

  private fun loadEngine(model: File) {
    engineReady = null
    start(Operation.LOADING, "Preparing translation…")
    val gpu = useGpu
    WORKER.execute {
      val result = runCatching { translationEngine.open(model, gpu) }
      onScreen {
        operation = null
        val opened = result.getOrNull()
        engineReady = opened
        message = when {
          opened == null -> "Translation could not start. Try another device."
          gpu && opened.backend == "CPU" -> "The GPU could not start. Translating on CPU."
          else -> ""
        }
        result.exceptionOrNull()?.let { Log.e(TranslationEngine.TAG, "Engine startup failed", it) }
        refreshActions()
        dispatch()
      }
    }
  }

  private fun dispatch() {
    val ready = engineReady ?: return
    if (operation != null || taking) return
    when {
      pending.isNotEmpty() -> translate(pending.removeFirst())
      takeRequested -> beginTake()
      pendingSelfTest -> {
        pendingSelfTest = false
        start(Operation.TESTING, "Running the developer self-test…")
        WORKER.execute {
          val passed = runCatching { AutoRun.run(translationEngine, ready.backend, filesDir) }.getOrDefault(false)
          onScreen {
            operation = null
            message = if (passed) "Self-test passed." else "Self-test failed."
            refreshActions()
            dispatch()
          }
        }
      }
    }
  }

  private fun translate(bubble: Bubble) {
    bubble.startTranslation()
    views.getValue(bubble).update(bubble)
    start(Operation.TRANSLATING, "")
    WORKER.execute {
      val result = runCatching {
        translationEngine.translate(bubble.original, bubble.source, bubble.target) { streamed ->
          onScreen {
            bubble.stream(streamed)
            views.getValue(bubble).update(bubble)
          }
        }.also { check(it.text.isNotBlank()) }
      }
      onScreen {
        operation = null
        val translation = result.getOrNull()
        if (translation == null) {
          val reason = if (result.exceptionOrNull() is TranslationEngine.TextTooLong) {
            "This text is too long. Select a shorter passage."
          } else "Translation could not finish. Try again."
          bubble.fail(reason)
        } else {
          bubble.finish(translation.text, translation.totalMs)
          if (bubble.outgoing) {
            clipboard.setPrimaryClip(ClipData.newPlainText("Translation", translation.text))
          }
        }
        views.getValue(bubble).update(bubble)
        if (bubble === takeBubble) {
          if (translation != null) finishTakeTurn(bubble, translation)
          else endTake()
        }
        refreshActions()
        dispatch()
      }
    }
  }

  private fun beginTake() {
    takeRequested = false
    if (runCatching { report.writeText("") }.isFailure) {
      message = "Could not create the take report."
      return
    }
    taking = true
    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    screen.sheet.dismiss()
    screen.input.clearFocus()
    getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(screen.input.windowToken, 0)
    screen.showPair(Language.CHINESE)
    chat = ChatState()
    views.clear()
    screen.reset()
    screen.input.setText("")
    val bubble = requireNotNull(chat.incoming(assetText("landlord.txt"), Language.CHINESE))
    takeBubble = bubble
    showBubble(bubble)
    refreshActions()
    main.postDelayed({ translate(bubble) }, 1500)
  }

  private fun finishTakeTurn(bubble: Bubble, translation: Translation) {
    val line = JSONObject(takeRecord(bubble, translation, checkNotNull(engineReady))).toString()
    if (runCatching { report.appendText(line + "\n") }.isFailure) {
      message = "Could not save the take report."
      endTake()
      return
    }
    Log.i(TranslationEngine.TAG, line)
    if (bubble.outgoing) {
      endTake()
    } else {
      playTakeReply(
        assetText("reply.txt"),
        after = { delay, action -> main.postDelayed(action, delay) },
        type = { screen.input.append(it.toString()) },
        press = { screen.send.isPressed = it },
        send = { screen.send.performClick() },
      )
    }
  }

  private fun endTake() {
    takeBubble = null
    taking = false
    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    screen.showPair(partner)
  }

  private fun assetText(name: String) = assets.open(name).bufferedReader(Charsets.UTF_8).use { it.readText().trim() }

  private fun start(next: Operation, text: String) {
    operation = next
    message = text
    refreshActions()
  }

  private fun refreshActions() {
    val idle = operation == null
    val downloading = operation == Operation.DOWNLOADING
    screen.modelControls(modelSetupVisibility(
      needsModel = verifiedModel == null && modelStore != null,
      checking = operation == Operation.CHECKING,
      debug = BuildConfig.DEBUG
    ), downloading, idle, pauseDownload.get())
    screen.backend.isEnabled = idle
    screen.send.isSoundEffectsEnabled = !taking
    screen.send.isEnabled = sendEnabled(engineReady != null, taking, screen.input.text)
  }

  private fun onScreen(action: () -> Unit) {
    main.post { if (!isDestroyed) action() }
  }

  companion object {
    private val WORKER = Executors.newSingleThreadExecutor()
  }
}
