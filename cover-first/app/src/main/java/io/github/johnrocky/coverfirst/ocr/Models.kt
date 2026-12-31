// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.coverfirst.ocr

import java.io.File
import java.io.InputStream
import java.security.MessageDigest

data class PinnedFile(val file: String, val bytes: Long, val sha256: String? = null)

const val MODEL_REPO = "litert-community/PP-OCRv6-Small-LiteRT"
const val MODEL_REVISION = "a9b2febf2022fdd48ac2b5522115d6db3f8e214e"

val MODEL_FILES = linkedMapOf(
    "det" to PinnedFile("ppocrv6_small_det_640_fp32.tflite", 12380664, "ec9430b6e592ffb28e83b6bab539262a30d267d2475c136b193926ad83835768"),
    "rec320" to PinnedFile("ppocrv6_small_rec_320_fp32.tflite", 21477068, "569bae77214a57476106ae66996f4ba4ef3ac66f81d150966c44e31a8fb0ae36"),
    "rec640" to PinnedFile("ppocrv6_small_rec_640_fp32.tflite", 21477068, "904c9a589763123d8a4c01d205c78669cfe3723b2a23b2221bdeb26fccc66a5d"),
    "rec960" to PinnedFile("ppocrv6_small_rec_960_fp32.tflite", 21476976, "cc72f0f41729e0e5d66194ff657d25cdd10646a2066a780e01b13357135e553e"),
    "characters" to PinnedFile("characters.json", 168510, "9c89db8aa95ad30c83ee305d53d366c6bba3f85ff2eab0375ef345fd50b0674a"),
)

private fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val n = input.read(buffer)
            if (n < 0) break
            digest.update(buffer, 0, n)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
}

/**
 * The model files come inside the app. LiteRT opens files, not assets: copy into [dir] each one that is not there
 * byte for byte. A copy gets its name only when it is whole, so a start that was stopped leaves no broken file behind.
 */
fun unpackModels(dir: File, files: Collection<PinnedFile> = MODEL_FILES.values, open: (String) -> InputStream) {
    check(dir.isDirectory || dir.mkdirs()) { "Could not make the folder ${dir.name}." }
    for (spec in files) {
        val file = File(dir, spec.file)
        if (file.isFile && file.length() == spec.bytes && (spec.sha256 == null || sha256(file) == spec.sha256)) continue
        val part = File(dir, "${spec.file}.part")
        try {
            open(spec.file).use { input -> part.outputStream().use { output -> input.copyTo(output, 128 * 1024) } }
            check(part.length() == spec.bytes && (spec.sha256 == null || sha256(part) == spec.sha256)) {
                "Incomplete or invalid ${spec.file}"
            }
            check(part.renameTo(file)) { "Could not write ${spec.file}." }
        } finally {
            part.delete()
        }
    }
}

/** Verify every pinned byte at initialization, even for the lazily compiled models. */
fun verifyModels(dir: File) {
    for (spec in MODEL_FILES.values) {
        val file = File(dir, spec.file)
        require(file.isFile) { "Missing model file: ${spec.file}." }
        require(file.length() == spec.bytes) { "Wrong size for ${spec.file}: ${file.length()} bytes, expected ${spec.bytes}." }
        require(sha256(file) == spec.sha256) { "Wrong SHA-256 for ${spec.file}." }
    }
}
