package com.johnrocky.photosearch

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption

data class Photo(
    val id: String,
    val hash: String,
    val page: String = "",
    val author: String = "",
    val title: String = "",
) {
    fun open(context: Context): InputStream =
        if (page.isEmpty()) File(context.filesDir, "gallery/$hash").inputStream()
        else context.assets.open("photos/$id.jpg")
}

private class Index(context: Context) : SQLiteOpenHelper(context, "gallery.db", null, 1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE vectors (sha TEXT PRIMARY KEY, embedding BLOB NOT NULL)")
    }

    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) = error("Unknown index version")

    fun get(hash: String): FloatArray? =
        readableDatabase.rawQuery("SELECT embedding FROM vectors WHERE sha=?", arrayOf(hash)).use {
            c ->
            if (!c.moveToFirst()) null
            else
                FloatArray(1024).also {
                    ByteBuffer.wrap(c.getBlob(0))
                        .order(ByteOrder.LITTLE_ENDIAN)
                        .asFloatBuffer()
                        .get(it)
                }
        }

    fun put(hash: String, vector: FloatArray) {
        require(vector.size == 1024 && vector.all(Float::isFinite))
        val bytes = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN)
        bytes.asFloatBuffer().put(vector)
        writableDatabase.insertOrThrow(
            "vectors",
            null,
            ContentValues().apply {
                put("sha", hash)
                put("embedding", bytes.array())
            },
        )
    }
}

data class GalleryState(
    val photos: List<Photo>,
    val thumbnails: Map<String, Bitmap>,
    val indexed: Int,
    val status: String,
    val needsModels: Boolean,
    val ready: Boolean,
) {
    val readyForTake: Boolean
        get() =
            ready && photos.isNotEmpty() && indexed == photos.size && thumbnails.size == photos.size
}

data class Result(val query: String, val hits: List<Hit>, val graphMs: Double, val totalMs: Double)

class Gallery private constructor(private val context: Context) {
    companion object {
        @Volatile private var instance: Gallery? = null

        fun get(context: Context): Gallery =
            instance
                ?: synchronized(this) {
                    instance ?: Gallery(context.applicationContext).also { instance = it }
                }
    }

    private val main = Handler(Looper.getMainLooper())
    private val worker = Handler(HandlerThread("Photo search").apply { start() }.looper)
    private val index = Index(context)
    private val files = ModelFiles(context)
    private var graphs: Graphs? = null
    private val vectors = linkedMapOf<String, FloatArray>()
    private val photos = mutableListOf<Photo>()
    private var snapshot = emptyList<Photo>()
    private var thumbnails = emptyMap<String, Bitmap>()
    private val failures = mutableSetOf<String>()
    private var status = ""
    private var needsModels = false
    private var scheduled = false
    private var start = 0L
    private val times = mutableListOf<Double>()
    var observe: ((GalleryState) -> Unit)? = null

    init {
        worker.post {
            context.assets.open("photos.tsv").bufferedReader().useLines { lines ->
                lines.drop(1).forEach {
                    val v = it.split('\t')
                    if (v.last() == "include") photos.add(Photo(v[0], v[7], v[1], v[4], v[5]))
                }
            }
            val personal = File(context.filesDir, "gallery").apply { mkdirs() }
            personal
                .listFiles()
                ?.filter { it.name.matches(Regex("[0-9a-f]{64}")) }
                ?.sortedBy { it.name }
                ?.forEach { photos.add(Photo(it.name, it.name)) }
            for (photo in photos) index.get(photo.hash)?.let { vectors[photo.id] = it }
            prepareGallery()
            load(false)
        }
    }

    // Publish each gallery and its thumbnails together. Searches can reorder the grid even
    // while the index is filling, so prepare new photos before their first visible frame.
    private fun prepareGallery() {
        val loaded = thumbnails.toMutableMap()
        for (photo in photos) {
            if (photo.hash in loaded) continue
            try {
                loaded[photo.hash] = photo.thumbnail(context)
            } catch (e: Exception) {
                Log.e("PhotoSearchIndex", "Thumbnail unavailable for ${photo.id}", e)
            }
        }
        thumbnails = loaded
        snapshot = photos.toList()
    }

    private fun publish() {
        val message =
            if (thumbnails.size < snapshot.size && status.isEmpty())
                "Some thumbnails could not be loaded"
            else status
        val state =
            GalleryState(snapshot, thumbnails, vectors.size, message, needsModels, graphs != null)
        main.post { observe?.invoke(state) }
    }

    fun refresh() {
        worker.post { publish() }
    }

    fun download() {
        worker.post { if (graphs == null) load(true) }
    }

    private fun load(download: Boolean) {
        try {
            needsModels = false
            files.prepare(download) {
                status = it
                publish()
            }
            graphs = Graphs(context, files.directory)
            beginIndex()
        } catch (e: Exception) {
            needsModels = true
            status = e.message ?: "Models unavailable"
            publish()
        }
    }

    private fun beginIndex() {
        start = SystemClock.elapsedRealtime()
        times.clear()
        schedule()
    }

    private fun schedule() {
        if (scheduled || graphs == null) {
            publish()
            return
        }
        scheduled = true
        worker.post {
            scheduled = false
            val photo = photos.firstOrNull { it.id !in vectors && it.id !in failures }
            if (photo == null) {
                if (thumbnails.size < photos.size) prepareGallery()
                status = if (failures.isEmpty()) "" else "Could not index ${failures.size} photos"
                val sorted = times.sorted()
                val median =
                    if (sorted.isEmpty()) 0.0
                    else (sorted[sorted.size / 2] + sorted[(sorted.size - 1) / 2]) / 2
                Log.i(
                    "PhotoSearchIndex",
                    "complete indexed=${vectors.size} N=${photos.size} elapsed_ms=${SystemClock.elapsedRealtime()-start} median_ms=$median new=${times.size}",
                )
                publish()
                return@post
            }
            status = "Indexing photos ${vectors.size}/${photos.size}"
            publish()
            try {
                val t = System.nanoTime()
                check(photo.open(context).use(::sha256) == photo.hash) { "Photo changed" }
                val vector = graphs!!.vision(photo.open(context).use(::decodeFrame))
                index.put(photo.hash, vector)
                vectors[photo.id] = vector
                val ms = (System.nanoTime() - t) / 1e6
                times += ms
                Log.i("PhotoSearchIndex", "id=${photo.id} ms=$ms")
            } catch (e: Exception) {
                failures += photo.id
                Log.e("PhotoSearchIndex", "Failed ${photo.id}", e)
            }
            schedule()
        }
    }

    fun add(uris: List<Uri>, error: (String) -> Unit) {
        worker.post {
            for (uri in uris.distinct()) {
                val dir = File(context.filesDir, "gallery").apply { mkdirs() }
                val tmp = File.createTempFile("picked-", ".part", dir)
                try {
                    requireNotNull(context.contentResolver.openInputStream(uri)).use { src ->
                        tmp.outputStream().use { src.copyTo(it) }
                    }
                    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                    BitmapFactory.decodeFile(tmp.path, bounds)
                    require(bounds.outWidth > 0 && bounds.outHeight > 0) {
                        "Cannot decode selected photo."
                    }
                    val hash = tmp.inputStream().use(::sha256)
                    if (photos.none { it.hash == hash }) {
                        Files.move(
                            tmp.toPath(),
                            File(dir, hash).toPath(),
                            StandardCopyOption.ATOMIC_MOVE,
                        )
                        photos += Photo(hash, hash)
                    }
                } catch (e: Exception) {
                    main.post { error(e.message ?: "Could not add photo") }
                } finally {
                    tmp.delete()
                }
            }
            prepareGallery()
            publish()
            if (!scheduled) beginIndex()
        }
    }

    fun search(query: String, done: (kotlin.Result<Result>) -> Unit) {
        worker.post {
            val result = runCatching {
                val g = requireNotNull(graphs) { "Download models first." }
                require(vectors.isNotEmpty()) { "Waiting for the first photo." }
                val caption = Caption(g.tokenizer.encode(query))
                g.prepareText()
                val t = System.nanoTime()
                val vector = g.text(caption)
                val afterGraph = System.nanoTime()
                val hits = rank(vector, vectors)
                Result(query, hits, (afterGraph - t) / 1e6, (System.nanoTime() - t) / 1e6)
            }
            main.post { done(result) }
        }
    }
}
