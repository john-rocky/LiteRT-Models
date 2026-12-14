package io.github.johnrocky.litert.tablereader

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.Executors
import org.json.JSONArray
import org.json.JSONObject

@SuppressLint("SetTextI18n")
class MainActivity : Activity() {
  private lateinit var ui: ReaderScreen
  private val photos = Executors.newSingleThreadExecutor()
  private var raster: Raster? = null
  private var input = ""
  private var photoVersion = 0
  private var engineReady = false
  private var engineError = false
  private var busy = false
  private var preparing = "Preparing model…"
  private var photoError: String? = null
  private var auto = false
  private var scheduled: Runnable? = null
  private var warm = false
  private var cameraFile: File? = null
  private val alive
    get() = !isFinishing && !isDestroyed

  override fun onCreate(saved: Bundle?) {
    super.onCreate(saved)
    ui = ReaderScreen(this)
    ui.read.setOnClickListener {
      cancelTake()
      if (engineError) loadEngine() else startRead(false)
    }
    ui.photo.onChange = {
      cancelTake()
      ui.clear()
    }
    ui.selectExample = { example -> choose("example:" + example.id, null) }
    ui.pick.setOnClickListener {
      cancelTake()
      external(Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*"), 1)
    }
    ui.take.setOnClickListener {
      cancelTake()
      try {
        val dir = File(cacheDir, "camera").apply { mkdirs() }
        val file = File.createTempFile("page-", ".jpg", dir)
        cameraFile = file
        val uri = FileProvider.getUriForFile(this, "$packageName.photos", file)
        external(
          Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
            putExtra(MediaStore.EXTRA_OUTPUT, uri)
            clipData = ClipData.newRawUri("Photo", uri)
            addFlags(
              Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
          },
          2,
        )
      } catch (e: Exception) {
        message(e)
      }
    }
    ui.copy.setOnClickListener {
      getSystemService(ClipboardManager::class.java)
        .setPrimaryClip(ClipData.newHtmlText("Table", ui.document.tsv(), ui.document.html()))
      Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
    }
    cameraFile = saved?.getString("camera")?.let(::File)
    warm = intent.getBooleanExtra("warm", false)
    val source =
      saved?.getString("input") ?: intent.getStringExtra("input") ?: "example:shift-week"
    choose(source, saved?.getString("crop") ?: intent.getStringExtra("crop"))
    auto = saved == null && intent.getBooleanExtra("autostart", false)
    loadEngine()
  }

  override fun onNewIntent(newIntent: Intent) {
    super.onNewIntent(newIntent)
    // Start a new activity instance so pending callbacks from the previous take cannot update it.
    finish()
    startActivity(Intent(newIntent).setClass(this, MainActivity::class.java).setFlags(0))
  }

  private fun external(request: Intent, code: Int) {
    try {
      startActivityForResult(request, code)
    } catch (e: android.content.ActivityNotFoundException) {
      message(IllegalStateException("No app can open this request."))
    }
  }

  @Deprecated("Uses platform activity result dispatch")
  override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
    super.onActivityResult(requestCode, resultCode, data)
    if (resultCode != RESULT_OK) return
    when (requestCode) {
      1 -> data?.data?.let { choose("picked-photo", null, picker = it) }
      2 -> cameraFile?.let { choose("camera-photo", null, camera = it) }
    }
  }

  override fun onSaveInstanceState(out: Bundle) {
    super.onSaveInstanceState(out)
    if (raster != null) {
      out.putString("input", input)
      out.putString("crop", ui.photo.box.coordinates().joinToString(","))
    }
    out.putString("camera", cameraFile?.absolutePath)
  }

  override fun onDestroy() {
    cancelTake()
    photos.shutdown()
    super.onDestroy()
  }

  private fun cancelTake() {
    auto = false
    scheduled?.let { ui.read.removeCallbacks(it) }
    scheduled = null
  }

  private fun message(e: Throwable) {
    Toast.makeText(this, e.localizedMessage ?: "Could not complete the request.", Toast.LENGTH_LONG)
      .show()
  }

  private fun choose(id: String, crop: String?, picker: Uri? = null, camera: File? = null) {
    cancelTake()
    val version = ++photoVersion
    raster = null
    photoError = null
    ui.photo.clear()
    ui.clear()
    refresh()
    photos.execute {
      try {
        val example =
          if (id.startsWith("example:"))
            TableReader.examples.firstOrNull { "example:" + it.id == id } ?: error("Unknown example.")
          else null
        val file =
          when {
            example != null ->
              File(cacheDir, example.file).apply {
                assets.open("examples/" + example.file).use { src ->
                  outputStream().use { src.copyTo(it) }
                }
              }
            picker != null || camera != null -> {
              val file = File.createTempFile("photo-", ".image", filesDir)
              try {
                val source =
                  if (picker != null) checkNotNull(contentResolver.openInputStream(picker))
                  else camera!!.inputStream()
                source.use { src -> file.outputStream().use { src.copyTo(it) } }
              } catch (e: Exception) {
                file.delete()
                throw e
              }
              camera?.delete()
              file
            }
            else -> {
              val path = File(id)
              (if (path.isAbsolute) path else File(filesDir, id)).canonicalFile.also {
                require(it.toPath().startsWith(filesDir.canonicalFile.toPath()) && it.isFile) {
                  "Choose a picture in the app’s files directory."
                }
              }
            }
          }
        val image = Photo.open(file)
        val initial =
          (crop?.let(Box::parse) ?: Box(0, 0, image.width, image.height))
            .checkBounds(image.width, image.height)
        val display = Photo.preview(image)
        runOnUiThread {
          if (alive && version == photoVersion) {
            input = if (picker != null || camera != null) file.name else id
            raster = image
            ui.photo.show(display, image, initial, crop != null)
            refresh()
          }
        }
      } catch (e: Exception) {
        runOnUiThread {
          if (alive && version == photoVersion) {
            photoError = e.localizedMessage ?: "Could not open picture."
            refresh()
          }
        }
      }
    }
  }

  private fun loadEngine() {
    engineError = false
    engineReady = false
    preparing = "Preparing model…"
    refresh()
    ReaderEngine.worker.execute {
      try {
        ReaderEngine.prepare(filesDir, cacheDir, intent.getStringExtra("backend") == "cpu") { update
          ->
          runOnUiThread {
            if (alive) {
              preparing = update
              refresh()
            }
          }
        }
        runOnUiThread {
          if (alive) {
            engineReady = true
            ui.backend.text = "Decoder ${ReaderEngine.backend} · Vision CPU"
            refresh()
          }
        }
      } catch (e: Exception) {
        runOnUiThread {
          if (alive) {
            engineError = true
            preparing = e.localizedMessage ?: "Model unavailable."
            refresh()
          }
        }
      }
    }
  }

  private fun refresh() {
    if (!::ui.isInitialized || !alive) return
    val ready = engineReady && raster != null
    ui.read.text = if (engineError) "Retry model" else "Read table"
    ui.read.isEnabled = !busy && (ready || engineError)
    ui.read.alpha = if (ui.read.isEnabled) 1f else .55f
    ui.pick.isEnabled = !busy
    ui.take.isEnabled = !busy
    ui.photo.isEnabled = !busy && raster != null
    ui.examples.forEach { it.isEnabled = !busy }
    ui.state.text =
      when {
        busy -> "Reading…"
        photoError != null -> photoError
        !engineReady -> preparing
        !ready -> "Opening picture…"
        else -> "READY"
      }
    if (ready && !busy && auto) {
      auto = false
      val version = photoVersion
      if (warm) startRead(true) else schedule(version)
    }
  }

  private fun schedule(version: Int) {
    val expectedBox = ui.photo.box
    val action = Runnable {
      scheduled = null
      if (
        alive &&
          !busy &&
          version == photoVersion &&
          ui.photo.box == expectedBox &&
          ui.read.isEnabled
      )
        startRead(false)
    }
    scheduled = action
    ui.read.postDelayed(action, 1500)
  }

  private fun startRead(hidden: Boolean) {
    val tapped = SystemClock.elapsedRealtime()
    val image = raster ?: return
    if (busy || !engineReady) return
    val box = ui.photo.box
    val version = photoVersion
    busy = true
    ui.clear()
    refresh()
    if (hidden) ui.state.text = "Warming model…"
    ReaderEngine.worker.execute {
      try {
        val png = File.createTempFile("table-", ".png", cacheDir)
        val result =
          try {
            png.outputStream().buffered().use { Picture.writePng(image, box, it) }
            ReaderEngine.read(png, tapped) { token ->
              if (!hidden) runOnUiThread {
                if (alive && version == photoVersion) ui.appendToken(token)
              }
            }
          } finally {
            png.delete()
          }
        runOnUiThread {
          if (alive) {
            if (hidden) {
              busy = false
              refresh()
              schedule(version)
            } else {
              ui.finishRead()
              try {
                record(box, result)
              } catch (e: Exception) {
                message(e)
              }
              busy = false
              refresh()
              if (intent.getBooleanExtra("copy", false) && ui.copy.isEnabled) {
                val document = ui.document
                ui.copy.postDelayed({
                  if (alive && !busy && document === ui.document && ui.copy.isEnabled) {
                    ui.copy.requestRectangleOnScreen(android.graphics.Rect(0, 0, ui.copy.width, ui.copy.height))
                    ui.copy.isPressed = true
                    ui.copy.performClick()
                    ui.copy.postDelayed({ ui.copy.isPressed = false }, 250)
                  }
                }, 1000)
              }
            }
          }
        }
      } catch (e: Exception) {
        runOnUiThread {
          if (alive) {
            busy = false
            refresh()
            ui.showReadFailure()
            message(e)
          }
        }
      }
    }
  }

  private fun record(box: Box, result: ReaderEngine.Result) {
    val json =
      JSONObject()
        .put("input", input)
        .put("crop", JSONArray(box.coordinates()))
        .put("backend", ReaderEngine.backend)
        .put("prompt", TableReader.prompt)
        .put("raw_answer", result.raw)
        .put("parsed_cells", JSONArray(ui.document.rows.map { row -> row.map { it.text } }))
        .put("table_found", ui.document.tableFound)
        .put("table_tags", JSONArray(ui.document.tags.toList()))
        .put("first_token_ms", result.firstMs ?: JSONObject.NULL)
        .put("total_ms", result.totalMs)
        .toString()
    val temp = File(filesDir, "last-read.tmp")
    temp.writeText(json + "\n")
    Files.move(
      temp.toPath(),
      File(filesDir, "last-read.json").toPath(),
      StandardCopyOption.ATOMIC_MOVE,
    )
    // Android limits log payloads. 900 UTF-16 units also fit for non-ASCII output.
    if (json.toByteArray().size <= 3900) Log.i("TableRead", json)
    else json.chunked(900).forEach { Log.i("TableRead", it) }
  }
}
