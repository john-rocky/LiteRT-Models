package io.github.johnrocky.followcrop

const val LIMIT_US = 60_000_000L

class Tap(val x: Float, val y: Float, val timeUs: Long, val atMs: Long)
class Frame(val tap: Tap, val timeUs: Long, val found: Boolean, val sample: Sample?, val stats: String?)

enum class Tick { STOP_POLLING, WAIT, CHECKPOINT, LIMIT }

fun Tap.limitReached(positionUs: Long) = positionUs - timeUs >= LIMIT_US

fun Tap.tick(active: Tap?, positionUs: Long, recordedUs: Long) = when {
    active !== this -> Tick.STOP_POLLING
    limitReached(positionUs) -> Tick.LIMIT
    positionUs - recordedUs >= 5_000_000 -> Tick.CHECKPOINT
    else -> Tick.WAIT
}

fun saveEnabled(replayUntilUs: Long, positionUs: Long, firstFoundUs: Long?) =
    positionUs >= replayUntilUs && firstFoundUs != null && positionUs - firstFoundUs >= 500_000

enum class Stop { SAVE, END, LIMIT }

fun clipEndUs(
    stop: Stop, fromUs: Long, previousUs: Long?, lastUs: Long, nextUs: Long?, durationMs: Long,
    positionUs: Long = lastUs
): Long {
    val limit = fromUs + LIMIT_US
    val duration = durationMs.takeIf { it > 0 }?.times(1000)
    require(lastUs in fromUs until limit)
    val intervalEnd = lastUs + (previousUs?.let { lastUs - it } ?: 41_667L)
    val estimate = nextUs ?: intervalEnd
    val end = when (stop) {
        Stop.END -> duration ?: estimate
        Stop.LIMIT -> limit
        Stop.SAVE -> if (positionUs > intervalEnd) minOf(positionUs, nextUs ?: limit) else estimate
    }
    return minOf(end, duration ?: limit).coerceIn(lastUs + 1, limit)
}

enum class Sound { NONE, KEEP, ASK }

fun soundtrack(audioTrackSupport: List<Boolean>, selected: Boolean, previous: Sound = Sound.NONE): Sound = when {
    previous == Sound.KEEP || selected || audioTrackSupport.any { it } -> Sound.KEEP
    audioTrackSupport.isEmpty() -> previous
    else -> Sound.ASK
}

data class Clip(
    val fromUs: Long, val toUs: Long, val crop: Double, val samples: List<Sample>,
    val frames: Int, val found: Int, val sound: Sound
)

// GL can run ahead of presentation. Only the next timestamp is useful from those pictures.
fun makeClip(
    stop: Stop, frames: List<Frame>, shownUs: Long, positionUs: Long,
    durationMs: Long, crop: Double, sound: Sound
): Clip {
    val from = frames.first().tap.timeUs
    val kept = frames.takeWhile { it.timeUs - from < LIMIT_US && (stop != Stop.SAVE || it.timeUs <= shownUs) }
    require(kept.isNotEmpty())
    val last = kept.last().timeUs.coerceAtLeast(from)
    val end = clipEndUs(stop, from, kept.getOrNull(kept.size - 2)?.timeUs, last,
        frames.getOrNull(kept.size)?.timeUs, durationMs, positionUs)
    // The seek matches the tap to a millisecond, which may put its first sample just before the tap.
    val samples = kept.mapNotNull { it.sample }.map { if (it.timeUs < from) it.copy(timeUs = from) else it }
    return Clip(from, end, crop, samples, kept.size, kept.count { it.found }, sound)
}
