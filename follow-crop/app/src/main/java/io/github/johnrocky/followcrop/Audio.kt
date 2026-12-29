package io.github.johnrocky.followcrop

import java.io.DataInputStream
import java.io.File

enum class Problem { SAVE, SOUND, WITH_SOUND }
data class Failure(val problem: Problem, val detail: String = "")

val Session.withSound get() = clip?.sound == Sound.KEEP && export?.omitSound != true
val Session.soundFailed get() = export?.failure?.problem == Problem.SOUND ||
    export?.failure?.problem == Problem.WITH_SOUND

val Session.offerSilent get() = clip?.sound == Sound.ASK ||
    (clip?.sound == Sound.KEEP && (export?.omitSound == true || soundFailed))

// Transformer may report only a generic codec error. Offer a choice without blaming the audio codec.
fun Session.transformFailure(error: Throwable): Failure {
    val detail = generateSequence(error) { it.cause }.take(6).joinToString(" / ").take(1500)
    val problem = when {
        !withSound -> Problem.SAVE
        listOf("audio", "aac", "mp4a").any { detail.contains(it, ignoreCase = true) } -> Problem.SOUND
        listOf("video/", "enospc", "no space left").any { detail.contains(it, ignoreCase = true) } -> Problem.SAVE
        else -> Problem.WITH_SOUND
    }
    return Failure(problem, detail)
}

fun Session.publishChecked(
    types: () -> List<String?>, samples: () -> Boolean, publish: () -> Unit
): Failure? {
    if (!writing || clip == null || clip.sound == Sound.ASK && export?.omitSound != true) {
        return Failure(Problem.SAVE, "No approved export")
    }
    if (withSound) {
        try {
            if (types().none { it?.startsWith("audio/") == true } || !samples()) {
                return Failure(Problem.SOUND, "Missing audio samples")
            }
        } catch (e: Exception) {
            return Failure(Problem.WITH_SOUND, e.toString().take(1500))
        }
    }
    publish()
    return null
}

// A declared track can be empty. Check the sample table of our unfragmented MP4.
fun File.hasAudioSamples(): Boolean = DataInputStream(inputStream().buffered()).use { input ->
    input.boxes(length(), "moov") { movie, _ ->
        input.boxes(movie, "trak") { track, _ ->
            input.boxes(track, "mdia") { media, _ -> input.audioTrack(media) }
        }
    }
}

private fun DataInputStream.audioTrack(length: Long): Boolean {
    var audio = false
    var data = false
    var timed = false
    boxes(length, "hdlr", "minf") { size, type ->
        if (type == "hdlr") {
            require(size >= 12)
            skipFully(8)
            audio = readInt() == 0x736f756e // soun
            skipFully(size - 12)
        } else boxes(size, "stbl") { table, _ ->
            boxes(table, "stsz", "stts") { bytes, box ->
                if (box == "stsz") data = hasData(bytes) else timed = hasTime(bytes)
                false
            }
        }
        false
    }
    return audio && data && timed
}

private fun DataInputStream.hasData(bytes: Long): Boolean {
    require(bytes >= 12)
    readInt()
    val fixed = readInt()
    val count = readInt()
    val entries = if (fixed == 0) count else 0
    require(count >= 0 && bytes >= 12 + 4L * entries)
    var data = fixed > 0 && count > 0
    repeat(entries) { if (readInt() > 0) data = true }
    skipFully(bytes - 12 - 4L * entries)
    return data
}

private fun DataInputStream.hasTime(bytes: Long): Boolean {
    require(bytes >= 8)
    readInt()
    val entries = readInt()
    require(entries >= 0 && bytes >= 8 + 8L * entries)
    var timed = false
    repeat(entries) {
        val count = readInt()
        val delta = readInt()
        if (count > 0 && delta > 0) timed = true
    }
    skipFully(bytes - 8 - 8L * entries)
    return timed
}

private fun DataInputStream.skipFully(size: Long) {
    var left = size
    while (left > 0) {
        val n = skipBytes(minOf(left, Int.MAX_VALUE.toLong()).toInt())
        require(n > 0)
        left -= n
    }
}

private fun DataInputStream.boxes(
    length: Long, vararg names: String, visit: (Long, String) -> Boolean
): Boolean {
    var left = length
    while (left >= 8) {
        val size = readInt().toLong() and 0xffffffffL
        val name = ByteArray(4).also { readFully(it) }.decodeToString()
        val header = if (size == 1L) 16L else 8L
        val total = when (size) {
            0L -> left
            1L -> readLong()
            else -> size
        }
        require(total in header..left)
        if (name !in names) skipFully(total - header)
        else if (visit(total - header, name)) return true
        left -= total
    }
    require(left == 0L)
    return false
}
