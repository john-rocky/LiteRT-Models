package io.github.johnrocky.litert.formulareader

import android.graphics.BitmapFactory
import java.io.File
import kotlin.math.abs
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], manifest = Config.NONE)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class PreparationTest {
  @Test
  fun phonePictureAndPromptMatchReference() {
    val dir = File(System.getenv("FORMULA_EVIDENCE") ?: "build/prepared").apply { mkdirs() }
    for (example in Formula.examples) {
      val name = example.id.removePrefix("maxwell-")
      val image = Photo.open(File("src/main/assets/examples", example.file))
      val png = File(dir, "kotlin-$name.png")
      png.outputStream().buffered().use { Picture.writePng(image, example.box, it) }
      val actual = BitmapFactory.decodeFile(png.path)
      val expected =
        javaClass.getResourceAsStream("/reference-$name.png")!!.use {
          BitmapFactory.decodeStream(it)
        }
      assertEquals(expected.width, actual.width)
      assertEquals(expected.height, actual.height)
      val a = IntArray(actual.width)
      val b = IntArray(a.size)
      var max = 0
      for (y in 0 until actual.height) {
        actual.getPixels(a, 0, a.size, 0, y, a.size, 1)
        expected.getPixels(b, 0, b.size, 0, y, b.size, 1)
        for (x in a.indices) for (shift in 0..16 step 8) {
          max = maxOf(max, abs((a[x] ushr shift and 255) - (b[x] ushr shift and 255)))
        }
      }
      File(dir, "pixels-$name.txt").writeText("${actual.width}x${actual.height} max_abs=$max/255\n")
      assertTrue("Maximum channel difference on $name = $max", max <= 2)
    }
    assertArrayEquals("Formula Recognition:".toByteArray(), Formula.prompt.toByteArray())
    File(dir, "kotlin-prompt.txt").writeText(Formula.prompt)
  }

  @Test
  fun cleanAnswers() {
    for (example in Formula.examples) {
      val name = example.id.removePrefix("maxwell-")
      val raw = javaClass.getResource("/reference-$name.txt")!!.readText()
      assertTrue(raw.startsWith("\\[") && raw.endsWith("\\]"))
      val expected = raw.substring(2, raw.length - 2)
      assertEquals(expected, Formula.clean(raw))
      assertEquals(expected, Formula.clean("$$" + expected + "$$"))
      System.getenv("FORMULA_EVIDENCE")?.let {
        File(it, "clean-$name.txt").writeText(Formula.clean(raw))
      }
    }
    assertEquals("No equation found.", Formula.clean("No equation found."))
  }

  @Test
  fun orientationComesBeforeCropping() {
    val src = Raster(2, 3, intArrayOf(1, 2, 3, 4, 5, 6))
    val expected =
      listOf("123456", "214365", "654321", "563412", "135246", "531642", "642531", "246135")
    for (i in 1..8) assertEquals(expected[i - 1], src.oriented(i).pixels.joinToString(""))
  }
}
