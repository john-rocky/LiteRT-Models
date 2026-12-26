package io.github.johnrocky.whosaidwhat

import android.content.Context
import io.github.johnrocky.whosaidwhat.people.PeopleModel
import io.github.johnrocky.whosaidwhat.speech.SpeechModel
import java.io.File

/**
 * The model files. They come inside the app, so that it needs no internet permission. LiteRT opens a model by its path and maps
 * it into memory; a file inside an app has no path of its own, so the first start copies them out.
 */
object Models {
    private val sizes = mapOf(
        PeopleModel.FRONT to 2_098_556L,
        PeopleModel.ENCODER to 198_694_768L,
        SpeechModel.MEL to 964_732L,
        SpeechModel.PRE to 18_402_700L,
        SpeechModel.DECODER to 24_267_072L,
        SpeechModel.CONFORMER to 1_217_291_232L,
    )

    fun folder(context: Context) = File(context.filesDir, "models")

    fun ready(context: Context) = sizes.all { (name, size) -> File(folder(context), name).length() == size }

    /** Copies what is not there yet. [onPart] gets 0..1. One call at a time: a second one waits, and then finds everything there. */
    @Synchronized
    fun unpack(context: Context, onPart: (Float) -> Unit) {
        val folder = folder(context).apply { mkdirs() }
        folder.listFiles { file -> file.extension == "part" }?.forEach { it.delete() } // half a file, from a start that was cut off
        val missing = sizes.filter { (name, size) -> File(folder, name).length() != size }
        val total = missing.values.sum()
        check(folder.usableSpace > total) { "This phone needs ${total / 100_000_000 / 10f} GB of free space for the models." }
        var done = 0L
        val buffer = ByteArray(1 shl 20)
        for ((name, size) in missing) {
            val part = File(folder, "$name.part")
            try {
                context.assets.open("models/$name").use { from ->
                    part.outputStream().use { to ->
                        while (true) {
                            val n = from.read(buffer)
                            if (n < 0) break
                            to.write(buffer, 0, n)
                            done += n
                            onPart(done.toFloat() / total)
                        }
                    }
                }
                check(part.length() == size && part.renameTo(File(folder, name))) { "A model file could not be copied." }
            } finally {
                part.delete() // not there any more when all went well
            }
        }
    }
}
