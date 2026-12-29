package io.github.johnrocky.followcrop

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.UUID

const val CAT = "asset:///cat.mp4"

data class Follow(val x: Float, val y: Float, val tapUs: Long, val positionUs: Long)

enum class Back { LEAVE, ASK, STOP, WAIT }

data class Session(
    val source: String = CAT, val follow: Follow? = null, val clip: Clip? = null,
    val export: Export? = null
) {
    val writing get() = export?.stage == Stage.WRITING
    val unknown get() = export?.stage == Stage.UNKNOWN
    val blocked get() = writing || unknown
    val saved get() = export?.takeIf { it.stage == Stage.PUBLISHED }?.output
    val displayName get() = export?.id?.let { "Follow Crop $it.mp4" }

    fun back(confirmed: Boolean, stopping: Boolean) = when {
        stopping || unknown -> Back.WAIT
        !writing -> Back.LEAVE
        confirmed -> Back.STOP
        else -> Back.ASK
    }

    fun following(x: Float, y: Float, tapUs: Long, positionUs: Long): Session {
        val position = positionUs.coerceIn(tapUs, tapUs + LIMIT_US)
        return Session(source, Follow(x, y, tapUs, position))
    }

    fun requestSave(allowSilent: Boolean = false): Session? {
        if (clip == null || blocked || saved != null) return null
        if (clip.sound == Sound.ASK && !allowSilent) return null
        if (allowSilent && !offerSilent) return null
        return copy(export = Export(UUID.randomUUID().toString(), omitSound = allowSilent))
    }

    fun terminal(outcome: Export) = if (outcome.stage == Stage.CANCELLED)
        Session(source, export = outcome) else copy(export = outcome)

    // A fresh start shows the cat, unless a save was cut off.
    fun opened(again: Boolean) = if (again || blocked) this else Session()

    fun picked(uri: String?) = if (uri == null || blocked) this else Session(uri)

    fun reconcile(check: Lookup): Session {
        val attempt = export ?: return this
        if (!writing && !unknown) return this
        return when (check) {
            is Lookup.Found -> terminal(attempt.copy(stage = Stage.PUBLISHED, output = check.uri))
            Lookup.Absent -> terminal(attempt.copy(stage = Stage.INTERRUPTED))
            Lookup.Unknown -> terminal(attempt.copy(stage = Stage.UNKNOWN))
        }
    }

    val previewSource get() = if (unknown || saved != null) null else source

    fun accessible(readable: (String) -> Boolean): Session? {
        val uri = previewSource ?: return this
        return takeIf { uri == CAT || readable(uri) }
    }

    fun discardOnPlaybackError() = !blocked && saved == null && !offerSilent
}

private const val VERSION = 2

class Checkpoints(
    private val file: File,
    private val acquire: (String) -> Unit,
    private val grants: () -> List<String>,
    private val release: (String) -> Unit,
    private val warn: (Exception) -> Unit
) {
    private var retained: String? = null

    fun read(): Session {
        file.replacement.delete()
        return if (file.exists()) file.readSession() else Session()
    }

    private fun attempt(action: () -> Unit): Boolean = try {
        action()
        true
    } catch (e: Exception) {
        warn(e)
        false
    }

    fun write(session: Session): Boolean {
        val source = session.source
        val changed = source != retained
        // A video that another app shared may be readable only for now: then it is asked for again later.
        if (changed && source != CAT) attempt { acquire(source) }
        if (!attempt { file.writeSession(session) }) return false
        if (changed) {
            retained = source
            attempt {
                for (old in grants()) if (old != source) attempt { release(old) }
            }
        }
        return true
    }
}

private val File.replacement get() = File(parentFile, "$name.tmp")

fun File.writeSession(session: Session) {
    val temp = replacement
    try {
        temp.outputStream().use { stream ->
            val out = DataOutputStream(stream.buffered())
            out.record(session)
            out.flush()
            stream.fd.sync()
        }
        Files.move(temp.toPath(), toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        temp.delete()
    }
}

private fun DataOutputStream.record(session: Session) {
    writeInt(VERSION)
    writeUTF(session.source)
    writeBoolean(session.follow != null)
    session.follow?.run {
        writeFloat(x)
        writeFloat(y)
        writeLong(tapUs)
        writeLong(positionUs)
    }
    writeBoolean(session.clip != null)
    session.clip?.run {
        writeLong(fromUs)
        writeLong(toUs)
        writeDouble(crop)
        writeInt(frames)
        writeInt(found)
        writeUTF(sound.name)
        writeInt(samples.size)
        for ((time, box) in samples) {
            writeLong(time)
            writeBoolean(box != null)
            if (box != null) {
                writeDouble(box.x0)
                writeDouble(box.x1)
                writeDouble(box.centre)
                writeDouble(box.lean)
            }
        }
    }
    writeBoolean(session.export != null)
    session.export?.run {
        writeUTF(id)
        writeUTF(stage.name)
        writeUTF(output.orEmpty())
        writeBoolean(omitSound)
        writeUTF(failure?.problem?.name.orEmpty())
        writeUTF(failure?.detail.orEmpty())
    }
}

fun File.readSession(): Session = DataInputStream(inputStream().buffered()).use { input ->
    val version = input.readInt()
    require(version in 1..VERSION)
    val source = input.readUTF()
    require(source == CAT || source.startsWith("content://"))
    val follow = if (!input.readBoolean()) null else {
        val point = Follow(input.readFloat(), input.readFloat(), input.readLong(), input.readLong())
        require(point.x in 0f..1f && point.y in 0f..1f && point.tapUs in 0..Long.MAX_VALUE - LIMIT_US)
        require(point.positionUs - point.tapUs in 0..LIMIT_US)
        point
    }
    val clip = if (!input.readBoolean()) null else {
        val from = input.readLong()
        val to = input.readLong()
        val crop = input.readDouble()
        val frames = input.readInt()
        val found = input.readInt()
        val sound = Sound.valueOf(input.readUTF())
        val count = input.readInt()
        require(follow == null && from >= 0 && to > from && to - from <= LIMIT_US && crop > 0 && crop <= 1)
        require(frames > 0 && found in 0..frames && count in 0..frames && count <= LIMIT_US / 1000 + 1)
        var previous = from - 1
        val samples = List(count) {
            val time = input.readLong()
            require(time > previous && time < to)
            previous = time
            val box = if (!input.readBoolean()) null else
                Box(input.readDouble(), input.readDouble(), input.readDouble(), input.readDouble())
            if (box != null) {
                require(box.x0 in 0.0..box.x1 && box.x1 <= 1 && box.centre.isFinite() && box.lean.isFinite())
            }
            Sample(time, box)
        }
        Clip(from, to, crop, samples, frames, found, sound)
    }
    val export = if (version == 1) {
        input.readLong().takeUnless { it == 0L }?.let { Export(it.toString(), omitSound = clip?.sound == Sound.ASK) }
    } else if (input.readBoolean()) {
        val id = input.readUTF()
        val stage = Stage.valueOf(input.readUTF())
        val uri = input.readUTF().ifEmpty { null }
        val omit = input.readBoolean()
        val problem = input.readUTF().ifEmpty { null }
        val detail = input.readUTF()
        Export(id, stage, uri, omit, problem?.let { Failure(Problem.valueOf(it), detail) })
    } else null
    if (export != null) {
        require(exportId.matches(export.id))
        require(clip?.sound != Sound.ASK || export.omitSound)
        require(export.failure == null || export.stage == Stage.FAILED)
        require(if (export.stage == Stage.CANCELLED) clip == null && follow == null else clip != null)
        require(export.output == null || export.output.startsWith("content://"))
        require(export.stage != Stage.PUBLISHED || export.output != null)
    }
    require(input.read() == -1)
    Session(source, follow, clip, export)
}

