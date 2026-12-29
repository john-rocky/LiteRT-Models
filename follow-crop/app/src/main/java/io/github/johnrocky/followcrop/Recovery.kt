package io.github.johnrocky.followcrop

import android.content.ContentResolver
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.provider.MediaStore
import android.provider.MediaStore.Video.Media
import android.util.Log
import java.io.File

// One queue orders startup cleanup, all checkpoint writes and Transformer calls.
val exportWorker by lazy { Handler(HandlerThread("Save tall video").apply { start() }.looper) }

class Recovery(private val context: Context) {
    private val file = File(context.filesDir, "session")
    private val store = context.contentResolver
    private val readFlag = Intent.FLAG_GRANT_READ_URI_PERMISSION
    private val checkpoints = Checkpoints(file,
        acquire = { store.takePersistableUriPermission(Uri.parse(it), readFlag) },
        grants = { store.persistedUriPermissions.map { it.uri.toString() } },
        release = { store.releasePersistableUriPermission(Uri.parse(it), readFlag) },
        warn = { Log.e(TAG, "Checkpoint or video access", it) }
    )

    fun read() = checkpoints.read()

    fun write(session: Session) = checkpoints.write(session)

    fun readable(source: String): Boolean {
        if (source == CAT) return true
        return try {
            store.openAssetFileDescriptor(Uri.parse(source), "r").use { it != null }
        } catch (e: Exception) {
            Log.e(TAG, "Opening saved source", e)
            false
        }
    }

    fun restore(previous: Session, startup: Boolean): Session {
        if (startup) {
            try {
                cleanCache(context.cacheDir) { Log.e(TAG, "Removing temporary movie", it) }
            } catch (e: Exception) {
                Log.e(TAG, "Cleaning cache", e)
            }
        }
        val lookup = previous.lookup(context.packageName,
            rows = { movies(previous, startup) },
            remove = { check(store.delete(Uri.parse(it), "${Media.IS_PENDING}=1", null) == 1) },
            warn = { Log.e(TAG, "Checking movies", it) }
        )
        return previous.reconcile(lookup)
    }

    private fun movies(session: Session, startup: Boolean): List<Movie>? {
        val collection = Media.EXTERNAL_CONTENT_URI
        val columns = arrayOf(Media._ID, Media.OWNER_PACKAGE_NAME, Media.RELATIVE_PATH,
            Media.DISPLAY_NAME, Media.IS_PENDING)
        val args = Bundle().apply {
            putInt(MediaStore.QUERY_ARG_MATCH_PENDING, MediaStore.MATCH_INCLUDE)
            val sweep = if (startup) "(${Media.OWNER_PACKAGE_NAME}=? AND ${Media.IS_PENDING}=1) OR " else ""
            putString(ContentResolver.QUERY_ARG_SQL_SELECTION,
                "${sweep}${Media.DISPLAY_NAME}=? OR ${Media._ID}=?")
            val id = session.export?.output?.substringAfterLast('/') ?: "-1"
            val filter = arrayOf(session.displayName.orEmpty(), id)
            putStringArray(ContentResolver.QUERY_ARG_SQL_SELECTION_ARGS,
                if (startup) arrayOf(context.packageName, *filter) else filter)
        }
        val movies = mutableListOf<Movie>()
        val cursor = store.query(collection, columns, args, null) ?: return null
        cursor.use { rows ->
            while (rows.moveToNext()) {
                val uri = ContentUris.withAppendedId(collection, rows.getLong(0))
                movies += Movie(uri.toString(), rows.getString(1), rows.getString(2),
                    rows.getString(3), rows.getInt(4) == 1)
            }
        }
        return movies
    }
}
