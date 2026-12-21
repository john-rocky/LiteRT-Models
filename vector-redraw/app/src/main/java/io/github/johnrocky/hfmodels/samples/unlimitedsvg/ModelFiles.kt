package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.io.File

internal class ModelFiles(externalFilesDir: File?, filesDir: File) {
  private val externalModel = externalFilesDir?.let { File(it, RELATIVE_PATH) }
  private val privateModel = File(filesDir, RELATIVE_PATH)
  private val recordFile = File(privateModel.absolutePath + ".verified.properties")

  fun find(): File? = externalModel?.takeIf { it.isFile } ?: privateModel.takeIf { it.isFile }

  fun verify(expectedSize: Long, expectedSha256: String): VerifiedModelFile =
    ModelFileVerifier.verify(find() ?: privateModel, expectedSize, expectedSha256, recordFile)

  companion object {
    const val DIRECTORY = "unlimited-svg"
    private const val FILE_NAME = "unlimited-svg.litertlm"
    private const val RELATIVE_PATH = "$DIRECTORY/$FILE_NAME"
    private const val EXTERNAL_PATH =
      "/sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/$RELATIVE_PATH"
    const val MISSING_MESSAGE = "Install the model at $EXTERNAL_PATH.\n" +
      "adb push $FILE_NAME $EXTERNAL_PATH"
  }
}
