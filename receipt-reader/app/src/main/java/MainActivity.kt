package io.github.johnrocky.litert.ovisreceipt

import android.app.Activity
import android.content.ClipData
import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.widget.PopupMenu
import androidx.core.content.FileProvider
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING
import org.json.JSONArray
import org.json.JSONObject

/** One photo, two ways to read it, and an optional hands-free run from adb. */
class MainActivity : Activity() {
  private lateinit var screen: ReceiptScreen
  private lateinit var prepared: File
  private var input: File? = null
  private var camera: File? = null
  private var keys = Receipt.defaultKeys
  private var fullText = false
  private var autostart = false
  private var ready = false
  private var retryModel = false
  private var generation = 0

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    prepared = File.createTempFile("prepared-", ".png", cacheDir)
    screen = ReceiptScreen(this)
    screen.fieldsMode.setOnClickListener { chooseMode(false) }
    screen.textMode.setOnClickListener { chooseMode(true) }
    screen.pick.setOnClickListener { launchPicker() }
    screen.take.setOnClickListener { launchCamera() }
    screen.examples.setOnClickListener { showExamples() }
    screen.read.setOnClickListener { if (retryModel) prepareEngine() else read() }

    openIntent(savedInstanceState)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    openIntent(null)
  }

  private fun openIntent(savedInstanceState: Bundle?) {
    keys =
      intent
        .getStringExtra("keys")
        ?.split(',')
        ?.map { it.trim() }
        ?.filter { it.isNotEmpty() }
        ?.takeIf { it.isNotEmpty() } ?: Receipt.defaultKeys
    fullText =
      savedInstanceState?.getBoolean("fullText") ?: (intent.getStringExtra("mode") == "full_text")
    autostart = savedInstanceState == null && intent.getBooleanExtra("autostart", false)
    camera = savedInstanceState?.getString("camera")?.let(::File)
    screen.setMode(fullText, keys)
    val requested = intent.getStringExtra("input")
    selectPhoto {
      when {
        savedInstanceState?.getString("input") != null ->
          File(savedInstanceState.getString("input")!!)
        requested != null -> {
          val file =
            File(requested)
              .let { if (it.isAbsolute) it else File(filesDir, requested) }
              .canonicalFile
          require(file.toPath().startsWith(filesDir.canonicalFile.toPath()) && file.isFile) {
            "Choose a photo inside the app's files directory."
          }
          file
        }
        else -> example("receipt.png")
      }
    }
  }

  override fun onSaveInstanceState(state: Bundle) {
    super.onSaveInstanceState(state)
    state.putString("input", input?.path)
    state.putString("camera", camera?.path)
    state.putBoolean("fullText", fullText)
  }

  private fun chooseMode(full: Boolean) {
    generation++
    fullText = full
    screen.setMode(fullText, keys)
    if (ready && input != null) screen.status.text = "READY"
  }

  private fun example(name: String): File {
    val dir = File(filesDir, "examples").apply { mkdirs() }
    return File(dir, name).also { target ->
      assets.open(name).use { src -> target.outputStream().use { src.copyTo(it) } }
    }
  }

  private fun showExamples() {
    generation++
    val choices =
      listOf("Receipt" to "receipt.png", "English page" to "page_en.png", "Table" to "table.png")
    PopupMenu(this, screen.examples).apply {
      choices.forEachIndexed { index, item -> menu.add(0, index, index, item.first) }
      setOnMenuItemClickListener { item ->
        val name = choices[item.itemId].second
        // Fields asks for receipt fields, so the page and the table open in Full text.
        val full = name != "receipt.png"
        if (full != fullText) chooseMode(full)
        selectPhoto { example(name) }
        true
      }
      show()
    }
  }

  @Suppress("DEPRECATION")
  private fun launchPicker() =
    launchCapture(Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*"), PICK)

  private fun launchCamera() {
    val dir = File(cacheDir, "camera").apply { mkdirs() }
    val output = File.createTempFile("receipt-", ".jpg", dir)
    camera = output
    val uri = FileProvider.getUriForFile(this, "$packageName.photos", output)
    launchCapture(
      Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
        putExtra(MediaStore.EXTRA_OUTPUT, uri)
        clipData = ClipData.newRawUri("Photo", uri)
        addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
      },
      CAMERA,
    )
  }

  @Suppress("DEPRECATION")
  private fun launchCapture(action: Intent, code: Int) {
    generation++
    try {
      startActivityForResult(action, code)
    } catch (_: android.content.ActivityNotFoundException) {
      screen.status.text = "No app is available for this action."
    }
  }

  @Deprecated("Receives the platform photo picker and camera results.")
  override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
    super.onActivityResult(requestCode, resultCode, data)
    if (resultCode != RESULT_OK) return
    when (requestCode) {
      CAMERA -> camera?.let { source -> selectPhoto { source } }
      PICK ->
        data?.data?.let { uri ->
          selectPhoto {
            File.createTempFile("picked-", ".image", cacheDir).also { target ->
              requireNotNull(contentResolver.openInputStream(uri)).use { src ->
                target.outputStream().use { src.copyTo(it) }
              }
            }
          }
        }
    }
  }

  private fun <T> work(action: () -> T, fail: (Throwable) -> Unit, success: (T) -> Unit) {
    ReaderEngine.worker.execute {
      val result = runCatching(action)
      runOnUiThread { if (!isFinishing && !isDestroyed) result.fold(success, fail) }
    }
  }

  private fun selectPhoto(source: () -> File) {
    val current = ++generation
    screen.controls(false)
    screen.clear()
    screen.photo.setImageDrawable(null)
    screen.status.text = "Preparing photo…"
    input = null
    work(
      {
        val file = source()
        file to Photo.prepare(file, prepared)
      },
      { e ->
        if (current == generation) {
          screen.status.text = e.message ?: "Could not open this photo."
          screen.controls(true, false)
          autostart = false
        }
      },
    ) { (file, bitmap) ->
      if (current == generation) {
        input = file
        screen.photo.setImageBitmap(bitmap)
        prepareEngine()
      }
    }
  }

  private fun prepareEngine() {
    val revision = generation
    screen.controls(false)
    screen.read.text = "Read receipt"
    screen.status.text = "Preparing the model..."
    work(
      {
        ReaderEngine.prepare(filesDir, cacheDir) { message ->
          runOnUiThread { if (!isDestroyed && revision == generation) screen.status.text = message }
        }
      },
      { e ->
        if (revision != generation) return@work
        retryModel = true
        ready = false
        screen.status.text = e.message ?: "Model preparation failed."
        screen.read.text = "Retry"
        screen.controls(true)
      },
    ) {
      if (revision != generation) return@work
      retryModel = false
      ready = true
      screen.status.text = "READY"
      screen.pill.visibility = View.VISIBLE
      screen.controls(true)
      if (autostart) {
        autostart = false
        val current = generation
        screen.read.postDelayed(
          {
            if (!isFinishing && !isDestroyed && current == generation && screen.read.isEnabled) {
              // Show the press a finger would make, then run the same path as a tap.
              screen.read.isPressed = true
              screen.read.postDelayed(
                {
                  screen.read.isPressed = false
                  if (!isDestroyed && current == generation) read()
                },
                220,
              )
            }
          },
          1500,
        )
      }
    }
  }

  private fun read() {
    val tapped = SystemClock.elapsedRealtime()
    val source = input ?: return
    if (!ready) return
    val revision = ++generation
    screen.clear()
    screen.controls(false)
    screen.status.text = "Reading…"
    screen.scanning(true)
    val ticker =
      object : Runnable {
        override fun run() {
          if (isDestroyed || revision != generation) return
          val seconds = (SystemClock.elapsedRealtime() - tapped) / 1000
          screen.status.text = "Reading… $seconds s"
          screen.status.postDelayed(this, 1000)
        }
      }
    screen.status.postDelayed(ticker, 1000)
    val request = ReadRequest(prepared, fullText, keys)
    work(
      {
        ReaderEngine.read(request, tapped) { chunk ->
          runOnUiThread {
            if (!isDestroyed && revision == generation) {
              if (request.fullText) {
                screen.markdown.append(chunk)
                screen.document.post { screen.document.fullScroll(View.FOCUS_DOWN) }
              } else screen.appendRaw(chunk)
            }
          }
        }
      },
      { e ->
        screen.scanning(false)
        screen.status.removeCallbacks(ticker)
        if (revision == generation) {
          screen.status.text = e.message ?: "Read failed."
          screen.controls(true)
        }
      },
    ) { result ->
      screen.scanning(false)
      screen.status.removeCallbacks(ticker)
      if (revision != generation) return@work
      val fields = if (fullText) null else Receipt.parse(result.raw, keys).fields
      screen.timing.text = "Read on this phone's CPU · offline"
      fields?.entries?.forEachIndexed { index, (key, value) ->
        screen.read.postDelayed(
          { if (revision == generation) screen.showField(key, value) },
          150L * index,
        )
      }
      val record =
        JSONObject()
          .apply {
            put("input_file", source.absolutePath)
            put("mode", if (fullText) "full_text" else "fields")
            put("prompt_task", request.task)
            put("keys", JSONArray(keys))
            put("raw_answer", result.raw)
            put("parsed_fields", if (fields == null) JSONObject.NULL else JSONObject(result.raw))
            put("first_token_ms", result.firstMs ?: JSONObject.NULL)
            put("total_ms", result.totalMs)
            put("backend", "cpu")
          }
          .toString()
      // Publish after the final highlight, so a take-mode screenshot shows the completed form.
      screen.read.postDelayed(
        {
          if (!isDestroyed && revision == generation) {
            screen.status.text =
              if (fullText || fields != null) "Read complete" else "Answer is not a JSON object."
            work(
              { publish(record) },
              { e ->
                screen.status.text = e.message ?: "Could not save the record."
                screen.controls(true)
              },
            ) {
              screen.controls(true)
            }
          }
        },
        if (fields.isNullOrEmpty()) 0 else 150L * (fields.size - 1) + 700,
      )
    }
  }

  private fun publish(record: String) {
    val temp = File.createTempFile("record-", ".tmp", filesDir)
    try {
      temp.writeText("$record\n")
      Files.move(
        temp.toPath(),
        File(filesDir, "last-read.json").toPath(),
        REPLACE_EXISTING,
        ATOMIC_MOVE,
      )
    } finally {
      temp.delete()
    }
    // Android limits each log entry to about 4 KiB. Keep long records lossless across entries.
    if (record.toByteArray().size <= 3800) Log.i("OvisReceipt", record)
    else {
      var start = 0
      while (start < record.length) {
        var end = minOf(start + 900, record.length)
        if (record[end - 1].isHighSurrogate()) end--
        Log.i("OvisReceipt", record.substring(start, end))
        start = end
      }
    }
  }

  override fun onDestroy() {
    screen.scanning(false)
    ReaderEngine.worker.execute { prepared.delete() }
    super.onDestroy()
  }

  private companion object {
    const val PICK = 1
    const val CAMERA = 2
  }
}
