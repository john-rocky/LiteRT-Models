package io.github.johnrocky.followcrop

import kotlin.math.abs

/**
 * How far from the subject's centre to look. All places are fractions of the video's width.
 *
 * A subject wider than the tall frame cannot be kept whole: then look towards the end that stands lower in
 * the picture. On an animal that comes closer this is the end with the head, because what is nearer to the
 * camera is lower. It begins a little before the subject fills the frame, so that the frame is there in time.
 *
 * [counts] holds the subject's pixels per column, [depths] the sum of their rows, [tall] its height in rows.
 */
fun lean(
    counts: IntArray, depths: LongArray, tall: Double,
    x0: Double, x1: Double, centre: Double, crop: Double
): Double {
    val span = x1 - x0
    if (span <= 0.7 * crop || tall <= 0) return 0.0
    fun meanRow(from: Double, to: Double): Double? {
        var pixels = 0
        var depth = 0L
        for (x in (from * counts.size).toInt() until minOf(counts.size, (to * counts.size).toInt())) {
            pixels += counts[x]
            depth += depths[x]
        }
        return if (pixels == 0) null else depth.toDouble() / pixels
    }
    val left = meanRow(x0, x0 + span / 4) ?: return 0.0
    val right = meanRow(x1 - span / 4, x1) ?: return 0.0
    val end = if (right > left) x1 - crop / 4 else x0 + crop / 4
    // The wider the subject and the clearer the difference, the more of the way.
    val share = minOf(1.0, abs(right - left) / (tall / 4)) * minOf(1.0, (span / crop - 0.7) / 0.5)
    return share * (end - centre)
}
