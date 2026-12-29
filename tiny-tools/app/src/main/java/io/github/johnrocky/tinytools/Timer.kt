package io.github.johnrocky.tinytools

internal data class TimerRun(val startedAt: Long? = null, val spent: Long = 0, val boot: Int = -1) {
    fun onBoot(currentBoot: Int) = takeUnless { startedAt != null && boot != currentBoot }

    fun elapsed(now: Long) = spent + (startedAt?.let { (now - it).coerceAtLeast(0) } ?: 0)
}

internal data class TimerPlace(val round: Int, val step: Int, val leftMs: Long, val lengthMs: Long) {
    val done get() = leftMs == 0L
    val seconds get() = (leftMs + 999) / 1000
}

private val Step.lengthMs get() = (seconds ?: 0) * 1000L
private val Tool.Timer.roundMs get() = steps.sumOf { it.lengthMs }
internal val Tool.Timer.wholeMs get() = roundMs.let { round ->
    val count = rounds ?: 1
    if (round > Long.MAX_VALUE / count) Long.MAX_VALUE else round * count
}

internal fun TimerRun.changed(old: Tool.Timer, next: Tool.Timer, now: Long): TimerRun? {
    if (old.steps.size != next.steps.size) return null
    val place = old.place(elapsed(now))
    if (place.done) return null
    val round = minOf(place.round, next.rounds ?: 1)
    val before = (round - 1) * next.roundMs + next.steps.take(place.step).sumOf { it.lengthMs }
    val into = minOf(place.lengthMs - place.leftMs, next.steps[place.step].lengthMs - 1_000L)
    return copy(startedAt = startedAt?.let { now }, spent = before + into)
}

internal fun Tool.Timer.place(elapsed: Long): TimerPlace {
    val roundMs = roundMs
    if (roundMs <= 0) return TimerPlace(1, 0, 0, 0)
    val rounds = rounds ?: 1
    if (elapsed / roundMs >= rounds) return TimerPlace(rounds, steps.lastIndex, 0, steps.last().lengthMs)
    val time = elapsed.coerceAtLeast(0)
    var inRound = time % roundMs
    for ((i, step) in steps.withIndex()) {
        val length = step.lengthMs
        if (inRound < length) return TimerPlace((time / roundMs).toInt() + 1, i, length - inRound, length)
        inRound -= length
    }
    error("The timer has no step at this time.")
}
