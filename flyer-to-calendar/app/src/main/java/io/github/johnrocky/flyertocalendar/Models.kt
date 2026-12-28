package io.github.johnrocky.flyertocalendar

import android.content.Context
import java.io.File

/**
 * The model comes inside the app, so that the app needs no internet permission. LiteRT-LM opens a model by its path; a file
 * inside an app has none, so the first start copies it out.
 */
object Models {
    private val NAME = if (BuildConfig.CPU) "Ternary-Bonsai-2-2B_int4.litertlm" else "Ternary-Bonsai-2-2B_int2_gpu.litertlm"
    private val SIZE = if (BuildConfig.CPU) 2_149_400_576L else 1_679_376_384L

    fun file(context: Context) = File(File(context.filesDir, "models"), NAME)

    fun ready(context: Context) = file(context).length() == SIZE

    /** Copies the model out. [onPart] gets 0..1. */
    fun unpack(context: Context, onPart: (Float) -> Unit) {
        val target = file(context)
        val folder = target.parentFile!!.apply { mkdirs() }
        val part = File(folder, "$NAME.part").apply { delete() }
        check(folder.usableSpace > SIZE) { "This phone needs 1.7 GB of free space for the model." }
        val buffer = ByteArray(1 shl 20)
        var done = 0L
        try {
            context.assets.open("models/$NAME").use { from ->
                part.outputStream().use { to ->
                    while (true) {
                        val n = from.read(buffer)
                        if (n < 0) break
                        to.write(buffer, 0, n)
                        done += n
                        onPart(done.toFloat() / SIZE)
                    }
                }
            }
            check(part.length() == SIZE && part.renameTo(target)) { "The model could not be copied." }
        } finally {
            part.delete() // not there any more when all went well
        }
    }
}
