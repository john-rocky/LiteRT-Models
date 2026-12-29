package io.github.johnrocky.followcrop

enum class Stage { WRITING, INTERRUPTED, CANCELLED, PUBLISHED, UNKNOWN, FAILED }

data class Export(
    val id: String, val stage: Stage = Stage.WRITING, val output: String? = null,
    val omitSound: Boolean = false, val failure: Failure? = null
)

// Stop runs on the main thread. Never hold the lock over a provider call.
class Publication(private val request: Export) {
    @Volatile var stopped = false
        private set
    private var publishing = false
    private var finished = false
    private var outcome = request.copy(stage = Stage.FAILED)

    @Synchronized fun stop(): Boolean {
        if (publishing || finished || stopped) return false
        stopped = true
        return true
    }

    fun publish(uri: String, update: () -> Boolean) {
        synchronized(this) {
            if (stopped || finished || publishing) return
            publishing = true
        }
        // An exception can arrive after the provider committed.
        outcome = request.copy(stage = Stage.UNKNOWN, output = uri)
        if (update()) outcome = outcome.copy(stage = Stage.PUBLISHED)
    }

    @Synchronized fun finish(failure: Failure? = null): Export? {
        if (finished) return null
        finished = true
        return when {
            stopped -> request.copy(stage = Stage.CANCELLED)
            publishing -> outcome
            else -> outcome.copy(failure = failure ?: Failure(Problem.SAVE))
        }
    }
}

// A kill at any point after the copy starts must leave a durable link to this row.
fun Session.publishPending(
    gate: Publication, uri: String, record: (Session) -> Boolean, copyMovie: () -> Unit,
    update: () -> Boolean, removeIfPending: () -> Unit
): Boolean {
    var published = false
    try {
        if (gate.stopped) return false
        check(record(copy(export = checkNotNull(export).copy(output = uri))))
        if (!gate.stopped) copyMovie()
        gate.publish(uri) {
            published = update()
            published
        }
        return published
    } finally {
        if (!published) removeIfPending()
    }
}

// Main-thread ownership lasts from accepting Save through the terminal checkpoint.
data class SaveState(
    val session: Session = Session(),
    val started: Boolean = false,
    val stopping: Boolean = false
) {
    fun replace(next: Session) = if (session.blocked) this else SaveState(next)

    fun rechecked(previous: Session, next: Session) =
        if (previous === session && session.unknown && previous.export?.id == next.export?.id)
            SaveState(next) else this

    fun stop() = if (session.writing && !stopping) copy(stopping = true) else this

    fun prepared(request: Session, recorded: Boolean, built: Boolean): SaveState {
        if (session !== request || !session.writing || started) return this
        if (!recorded || !built) return failed()
        return copy(started = true)
    }

    fun launch(cancel: () -> Unit, encode: () -> Unit) {
        if (started) {
            if (stopping) cancel() else encode()
        }
    }

    fun owns(id: String?) = started && session.writing && session.export?.id == id

    fun finished(result: Session, recorded: Boolean): SaveState {
        if (!owns(result.export?.id) || result.writing) return this
        if (!recorded && result.export?.stage == Stage.CANCELLED) return failed()
        return SaveState(result)
    }

    private fun failed() = SaveState(session.terminal(checkNotNull(session.export).copy(
        stage = Stage.FAILED, failure = Failure(Problem.SAVE))))
}

// Recreation can also happen while the first gallery query is still running.
class Screens {
    private var loading = false
    private var ready = false
    private var listener: (() -> Unit)? = null

    fun attach(changed: () -> Unit, load: () -> Unit) {
        listener = changed
        if (ready) changed()
        else if (!loading) {
            loading = true
            load()
        }
    }

    fun detach(changed: () -> Unit) {
        if (listener === changed) listener = null
    }

    fun refresh() {
        ready = true
        listener?.invoke()
    }
}
