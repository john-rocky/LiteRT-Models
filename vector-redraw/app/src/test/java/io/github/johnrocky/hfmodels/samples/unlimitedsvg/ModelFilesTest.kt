package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelFilesTest {
  @get:Rule val temporary = TemporaryFolder()

  private val externalFiles get() = File(temporary.root, "external/files")
  private val privateFiles get() = File(temporary.root, "private/files")
  private val modelFiles get() = ModelFiles(externalFiles, privateFiles)

  @Test
  fun externalModelTakesPriority() {
    val external = writeModel(externalFiles)
    writeModel(privateFiles)

    assertEquals(external, modelFiles.find())
    assertEquals(external.absolutePath, verify(modelFiles).path)
  }

  @Test
  fun privateModelIsUsedWhenExternalIsAbsent() {
    val privateModel = writeModel(privateFiles)

    assertEquals(privateModel, modelFiles.find())
    assertEquals(privateModel.absolutePath, verify(modelFiles).path)
  }

  @Test
  fun neitherModelExistsShowsExternalInstallCommand() {
    assertNull(modelFiles.find())
    val failure = assertThrows(IllegalStateException::class.java) { verify(modelFiles) }
    val path = "/sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg/unlimited-svg.litertlm"
    assertEquals("Install the model at $path.\nadb push unlimited-svg.litertlm $path", failure.message)
  }

  @Test
  fun unavailableExternalStorageStillUsesPrivateModel() {
    val privateModel = writeModel(privateFiles)
    val files = ModelFiles(null, privateFiles)

    assertEquals(privateModel, files.find())
    assertEquals(privateModel.absolutePath, verify(files).path)
  }

  @Test
  fun externalVerificationSavesAndReusesPrivateRecord() {
    val external = writeModel(externalFiles)
    val first = verify(modelFiles)
    assertTrue(File(modelPath(privateFiles).absolutePath + ".verified.properties").isFile)
    assertFalse(File(external.absolutePath + ".verified.properties").exists())

    // Same size and timestamp exercise the saved-digest shortcut for the external path.
    external.writeText("oops")
    assertTrue(external.setLastModified(first.lastModified))
    assertEquals(first, verify(modelFiles))
  }

  @Test
  fun changingToExternalPathRequiresDigestCheckEvenWithMatchingMetadata() {
    writeModel(privateFiles)
    val first = verify(modelFiles)
    val external = writeModel(externalFiles).apply { writeText("oops") }
    assertTrue(external.setLastModified(first.lastModified))

    val failure = assertThrows(IllegalStateException::class.java) { verify(modelFiles) }
    assertEquals("unlimited-svg.litertlm failed the SHA-256 check. Copy the pinned file again.", failure.message)
  }

  @Test
  fun invalidExternalSizeIsRejectedEvenWithPrivateModelPresent() {
    writeModel(privateFiles)
    writeModel(externalFiles).writeText("longer")

    val failure = assertThrows(IllegalStateException::class.java) { verify(modelFiles) }
    assertEquals("unlimited-svg.litertlm has the wrong size. Copy the pinned file again.", failure.message)
  }

  private fun modelPath(filesDir: File) = File(filesDir, "unlimited-svg/unlimited-svg.litertlm")

  private fun writeModel(filesDir: File) = modelPath(filesDir).apply {
    check(parentFile!!.mkdirs())
    writeText("good")
  }

  private fun verify(files: ModelFiles): VerifiedModelFile {
    val digest = MessageDigest.getInstance("SHA-256").digest("good".toByteArray())
    val hash = digest.joinToString("") { "%02x".format(it.toInt() and 0xff) }
    return files.verify(4, hash)
  }
}
