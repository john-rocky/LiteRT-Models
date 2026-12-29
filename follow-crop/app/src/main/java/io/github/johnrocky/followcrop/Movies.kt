package io.github.johnrocky.followcrop

import java.io.File

const val MOVIES = "Movies/Follow Crop"

private val tempName = Regex("""follow--?\d+\.mp4""")
val exportId = Regex("""\d+|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}""")
private val movieName = Regex("""(?:\.pending-\d+-)?Follow Crop (?:${exportId.pattern})\.mp4""")

fun abandonedTemp(name: String, isFile: Boolean) = isFile && tempName.matches(name)

fun cleanCache(directory: File, warn: (Exception) -> Unit) {
    for (file in directory.listFiles().orEmpty()) {
        try {
            if (abandonedTemp(file.name, file.isFile)) check(file.delete())
        } catch (e: Exception) {
            warn(e)
        }
    }
}

sealed interface Lookup {
    data class Found(val uri: String) : Lookup
    data object Absent : Lookup
    data object Unknown : Lookup
}

data class Movie(val uri: String, val owner: String?, val path: String?, val name: String?, val pending: Boolean)

fun Session.lookup(
    app: String, rows: () -> List<Movie>?, remove: (String) -> Unit, warn: (Exception) -> Unit
): Lookup {
    val movies = try {
        rows() ?: return Lookup.Unknown
    } catch (e: Exception) {
        warn(e)
        return Lookup.Unknown
    }
    var result: Lookup = Lookup.Absent
    for (row in movies) {
        val own = row.owner == app && row.path?.trimEnd('/') == MOVIES
        if (row.pending) {
            if (own && row.name != null && movieName.matches(row.name)) {
                try {
                    remove(row.uri)
                } catch (e: Exception) {
                    warn(e)
                }
            }
            continue
        }
        // MediaStore may return an external_primary URI for insertion into external.
        val recorded = export?.output
        val byId = recorded != null && recorded.substringAfterLast('/') == row.uri.substringAfterLast('/')
        if (!byId && (displayName == null || row.name != displayName)) continue
        when {
            !own && result == Lookup.Absent -> result = Lookup.Unknown
            own && byId -> result = Lookup.Found(checkNotNull(recorded))
            own && result !is Lookup.Found -> result = Lookup.Found(row.uri)
        }
    }
    return result
}
