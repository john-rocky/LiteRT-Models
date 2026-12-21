package com.voiceisolator

import android.app.Application
import android.util.Log
import com.voiceisolator.host.Audio
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.util.UUID

class VoiceIsolatorApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // Run once before any input jobs. Starting a second activity must not evict a live take.
        Engine.worker.execute { TakeFiles.prune(filesDir) }
    }
}

/** All writes, including recovery of an interrupted re-isolation, run on Engine.worker. */
internal class TakeFiles(filesDir: File, id: UUID) {
    companion object {
        fun prune(filesDir: File) {
            val folders = File(filesDir, "takes").listFiles().orEmpty().filter { it.isDirectory }
            for (old in folders.sortedByDescending { it.lastModified() }.drop(20)) {
                if (!old.deleteRecursively()) Log.w("VoiceIsolator", "Could not delete take ${old.name}")
            }
        }
    }

    private val dir = File(filesDir, "takes/$id")
    val original = File(dir, "original.wav")
    val voice = File(dir, "voice.wav")
    val removed = File(dir, "removed.wav")
    val record = File(dir, "record.json")

    fun file(track: Track) = when (track) {
        Track.ORIGINAL -> original
        Track.VOICE -> voice
        Track.REMOVED -> removed
    }

    // Keep source attribution with the immutable samples, even before the first render.
    // A private, word-aligned RIFF chunk follows data. WAV readers skip unknown chunks.
    fun create(samples: FloatArray, source: JSONObject) {
        dir.parentFile!!.mkdirs()
        check(dir.mkdir()) { "Could not create take" }
        try {
            Audio.write(original, samples)
            val bytes = source.toString().toByteArray()
            RandomAccessFile(original, "rw").use {
                it.seek(it.length())
                it.writeBytes("viap")
                it.writeInt(Integer.reverseBytes(bytes.size))
                it.write(bytes)
                if (bytes.size % 2 != 0) it.write(0)
                it.seek(4)
                it.writeInt(Integer.reverseBytes((it.length() - 8).toInt()))
            }
        } catch (e: Exception) {
            dir.deleteRecursively()
            throw e
        }
    }

    fun source(): JSONObject = RandomAccessFile(original, "r").use {
        // Audio.write always emits fmt followed by data in a 44-byte header.
        it.seek(40)
        val size = Integer.reverseBytes(it.readInt())
        it.seek(44L + size)
        check(it.readInt() == 0x76696170) { "Missing source information" } // viap
        val length = Integer.reverseBytes(it.readInt())
        check(length.toLong() in 1..(it.length() - it.filePointer))
        JSONObject(ByteArray(length).also(it::readFully).toString(Charsets.UTF_8))
    }

    private val voiceStage = File(dir, "voice.partial")
    private val removedStage = File(dir, "removed.partial")
    private val recordStage = File(dir, "record.partial")
    private val outputs = listOf(voice, removed, record)
    private fun backup(file: File) = File(dir, file.name + ".previous")

    private fun move(from: File, to: File) {
        check(from.renameTo(to)) { "Could not save ${to.name}" }
    }

    fun recover() {
        discardStages()
        if (!record.exists()) {
            // A previous pair is valid only with its marker. Restore that marker last.
            if (backup(record).isFile) {
                for (file in outputs) {
                    val old = backup(file)
                    if (old.isFile) move(old, file)
                }
            } else {
                // Interrupted first render. There was no published pair to restore.
                listOf(voice, removed).filter { it.isFile }.forEach { it.delete() }
            }
        }
        outputs.forEach { backup(it).delete() }
    }

    private fun discardStages() {
        for (file in listOf(voiceStage, removedStage, recordStage)) if (file.isFile) file.delete()
    }

    /** Put both WAVs in place before the silent clock can announce either path. */
    fun stage(clean: FloatArray, background: FloatArray) {
        recover()
        try {
            Audio.write(voiceStage, clean)
            Audio.write(removedStage, background)
            for (file in outputs) {
                check(!backup(file).exists()) { "Could not clear previous render" }
                check(!file.exists() || file.isFile) { "Could not replace ${file.name}" }
            }
            // Withdraw the previous marker first. Retain the backups until publication.
            for (file in outputs.asReversed()) if (file.exists()) move(file, backup(file))
            move(voiceStage, voice)
            move(removedStage, removed)
        } catch (e: Exception) {
            recover()
            throw e
        }
    }

    /** The record is the publication marker. Never expose a provisional playback time. */
    fun publish(line: String) {
        try {
            recordStage.outputStream().use {
                it.write((line + "\n").toByteArray())
                it.fd.sync()
            }
            move(recordStage, record)
        } catch (e: Exception) {
            recover()
            throw e
        }
        outputs.forEach { backup(it).delete() }
    }
}
