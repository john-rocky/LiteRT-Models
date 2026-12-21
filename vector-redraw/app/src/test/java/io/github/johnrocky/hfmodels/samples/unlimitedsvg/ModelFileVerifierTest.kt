package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelFileVerifierTest {
  @get:Rule val temporary = TemporaryFolder()

  @Test
  fun matchingRecordSkipsHashing() {
    val model = modelFile()
    val first = verify(model)
    val record = File(model.absolutePath + ".verified.properties")
    assertTrue(record.isFile)

    // A digest of these different bytes would fail. The same size and timestamp hit the record.
    model.writeText("oops")
    assertTrue(model.setLastModified(first.lastModified))
    assertEquals(first, verify(model))
  }

  @Test
  fun changedTimestampHashesAgainAndOnlyStoresSuccessfulChecks() {
    val model = modelFile()
    val first = verify(model)
    val record = File(model.absolutePath + ".verified.properties")

    model.writeText("oops")
    assertTrue(model.setLastModified(first.lastModified + 10_000))
    val failure = assertThrows(IllegalStateException::class.java) { verify(model) }
    assertEquals("model.litertlm failed the SHA-256 check. Copy the pinned file again.", failure.message)
    assertFalse(record.exists())

    model.writeText("good")
    assertTrue(model.setLastModified(first.lastModified + 20_000))
    val verifiedAgain = verify(model)
    assertEquals(model.lastModified(), verifiedAgain.lastModified)
    assertTrue(record.isFile)
  }

  @Test
  fun changedSizeKeepsTheSizeErrorEvenWithTheSameTimestamp() {
    val model = modelFile()
    val first = verify(model)

    model.writeText("longer")
    assertTrue(model.setLastModified(first.lastModified))
    val failure = assertThrows(IllegalStateException::class.java) { verify(model) }
    assertEquals("model.litertlm has the wrong size. Copy the pinned file again.", failure.message)
  }

  @Test
  fun missingFileKeepsTheInstallMessage() {
    val model = File(temporary.root, "unlimited-svg/model.litertlm")
    val failure = assertThrows(IllegalStateException::class.java) { verify(model) }
    val path = "/sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg/unlimited-svg.litertlm"
    assertEquals("Install the model at $path.\nadb push unlimited-svg.litertlm $path", failure.message)
  }

  @Test
  fun aCopiedRecordForAnotherPathCannotSkipHashing() {
    val original = modelFile()
    val first = verify(original)
    val other = temporary.newFile("copy.litertlm").apply { writeText("oops") }
    assertTrue(other.setLastModified(first.lastModified))
    File(original.absolutePath + ".verified.properties").copyTo(File(other.absolutePath + ".verified.properties"))
    assertThrows(IllegalStateException::class.java) { verify(other) }
  }

  private fun modelFile() = temporary.newFile("model.litertlm").apply { writeText("good") }

  private fun verify(file: File): VerifiedModelFile {
    val digest = MessageDigest.getInstance("SHA-256").digest("good".toByteArray())
    val hash = digest.joinToString("") { "%02x".format(it.toInt() and 0xff) }
    return ModelFileVerifier.verify(file, 4, hash, File(file.absolutePath + ".verified.properties"))
  }
}
