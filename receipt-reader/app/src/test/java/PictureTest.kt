package io.github.johnrocky.litert.ovisreceipt

import android.graphics.BitmapFactory
import java.io.File
import java.security.MessageDigest
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], manifest = Config.NONE)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class PictureTest {
  @Test
  fun preparedPhotos() {
    val evidence = System.getenv("OVIS_EVIDENCE")?.let(::File)
    val golden =
      java.util.Properties().apply {
        PictureTest::class.java.getResourceAsStream("/picture.properties")!!.use { load(it) }
      }
    val wrong = mutableListOf<String>()
    for (name in golden.stringPropertyNames().sorted()) {
      val isSample = name.endsWith(".png")
      if (!isSample && evidence == null) continue
      val input = if (isSample) File("src/main/assets", name) else File(evidence, "inputs/$name")
      val dir =
        if (evidence == null) File("build/prepared", name)
        else File(evidence, input.nameWithoutExtension)
      dir.mkdirs()
      val png = File(dir, "kotlin.png")
      Photo.prepare(input, png).recycle()
      if (evidence != null && name == "receipt.png") {
        for (fullText in listOf(false, true)) {
          val request = ReadRequest(png, fullText, Receipt.defaultKeys)
          assertEquals(Part.Image(png.absolutePath), request.parts.first())
          val textPart = request.parts.last() as Part.Text
          File(dir, "kotlin-${request.task}.prompt").writeText(textPart.text)
        }
      }
      val actual = BitmapFactory.decodeFile(png.path)
      assertEquals(768, actual.width)
      assertEquals(1344, actual.height)
      val digest = MessageDigest.getInstance("SHA-256")
      val gold =
        if (evidence != null)
          requireNotNull(BitmapFactory.decodeFile(File(dir, "kie_fields.png").path))
        else null
      fun pixels(bitmap: android.graphics.Bitmap): IntArray =
        IntArray(bitmap.width * bitmap.height).also {
          bitmap.getPixels(it, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        }
      val actualPixels = pixels(actual)
      val expectedPixels = gold?.let(::pixels)
      val shifts = intArrayOf(16, 8, 0)
      var largest = 0
      for (index in actualPixels.indices) {
        val pixel = actualPixels[index]
        val expected = expectedPixels?.get(index) ?: 0
        for (shift in shifts) {
          val channel = pixel ushr shift and 255
          digest.update(channel.toByte())
          if (gold != null) largest = maxOf(largest, abs(channel - (expected ushr shift and 255)))
        }
      }
      val hash = digest.digest().joinToString("") { "%02x".format(it) }
      if (gold != null) {
        File(dir, "pixels.txt").writeText("$name max_abs=$largest rgb_sha256=$hash\n")
        assertTrue("$name max_abs=$largest", largest <= 2)
      } else if (golden.getProperty(name) != hash) wrong += "$name=$hash"
    }
    assertTrue("prepared pictures differ: ${wrong.joinToString("; ")}", wrong.isEmpty())
  }
}
