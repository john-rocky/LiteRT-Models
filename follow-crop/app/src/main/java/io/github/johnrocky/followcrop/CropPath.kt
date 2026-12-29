package io.github.johnrocky.followcrop

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.roundToLong

// lean: how far from the centre to look, see Aim.kt.
data class Box(val x0: Double, val x1: Double, val centre: Double, val lean: Double = 0.0)
data class Sample(val timeUs: Long, val box: Box?)

private const val LEAN_SECONDS = 0.23
private const val LIVE_SECONDS = 0.10

private class Bounds(box: Box, crop: Double) {
    private val aim = (box.centre + box.lean).coerceIn(box.x0, box.x1)

    // The frame's left edge stays between the subject's left end and the place that puts its right end on the
    // frame's right edge. So one that fits is always whole, and a wider one always fills the frame.
    val lo = minOf(box.x0, box.x1 - crop).coerceIn(0.0, 1 - crop)
    val hi = maxOf(box.x0, box.x1 - crop).coerceIn(lo, 1 - crop)

    // Inside that, the place to look at stays in the middle third.
    val a = (aim - 2 * crop / 3).coerceIn(lo, hi)
    val b = (aim - crop / 3).coerceIn(lo, hi)
    val centred = aim - crop / 2
}

class LivePath(private val crop: Double) {
    private var left = (1 - crop) / 2
    private var lean = 0.0
    private var previousUs: Long? = null
    private var started = false
    private var last: Sample? = null
    private var before: Sample? = null

    // A picture that was tracked.
    fun update(sample: Sample): Double {
        before = last
        last = sample
        return move(sample.timeUs, sample.box)
    }

    // A picture that was not: the subject is taken to go on as it did between the last two that were.
    fun glide(timeUs: Long): Double {
        val b = last ?: return left
        val a = before
        if (b.box == null || a?.box == null) return move(timeUs, b.box)
        val t = 1 + ((timeUs - b.timeUs).toDouble() / (b.timeUs - a.timeUs)).coerceIn(0.0, 1.0)
        val x0 = mix(a.box.x0, b.box.x0, t).coerceIn(0.0, 1.0)
        val x1 = mix(a.box.x1, b.box.x1, t).coerceIn(x0, 1.0)
        return move(timeUs, Box(x0, x1, mix(a.box.centre, b.box.centre, t), mix(a.box.lean, b.box.lean, t)))
    }

    private fun move(timeUs: Long, box: Box?): Double {
        val seconds = (timeUs - (previousUs ?: timeUs)) / 1e6
        previousUs = timeUs
        if (box == null) return left
        val share = 1 - exp(-seconds / LIVE_SECONDS)
        lean = if (started) lean + (box.lean - lean) * share else box.lean
        val bounds = Bounds(box.copy(lean = lean), crop)
        if (!started) {
            left = bounds.centred.coerceIn(bounds.a, bounds.b)
            started = true
        } else {
            val target = left.coerceIn(bounds.a, bounds.b)
            left = (left + (target - left) * share).coerceIn(bounds.lo, bounds.hi)
        }
        return left
    }
}

private fun mix(a: Double, b: Double, t: Double) = a + (b - a) * t

class CropPath(
    val crop: Double,
    private val from: Long,
    private val rate: Int,
    private val left: DoubleArray
) {
    fun leftAt(timeUs: Long): Double {
        val p = ((timeUs - from) * (rate / 1e6)).coerceIn(0.0, left.lastIndex.toDouble())
        val i = p.toInt()
        return mix(left[i], left[minOf(i + 1, left.lastIndex)], p - i)
    }
}

// A hit lasts until the next sample. Interpolate only between adjacent hits.
private fun resample(samples: List<Sample>, timeUs: Long): Box? {
    val index = samples.binarySearchBy(timeUs) { it.timeUs }
    val i = if (index >= 0) index else maxOf(0, -index - 2)
    val first = samples.getOrNull(i) ?: return null
    val a = first.box ?: return null
    val next = samples.getOrNull(i + 1) ?: return a
    val b = next.box ?: return a
    val t = (timeUs - first.timeUs).coerceAtLeast(0).toDouble() / (next.timeUs - first.timeUs)
    return Box(mix(a.x0, b.x0, t), mix(a.x1, b.x1, t), mix(a.centre, b.centre, t), mix(a.lean, b.lean, t))
}

// The lean, made calm from both sides: it knows the whole way, so it does not come late.
private fun calm(samples: List<Sample>): List<Sample> {
    val lean = DoubleArray(samples.size) { samples[it].box?.lean ?: 0.0 }
    fun pass(order: IntProgression) {
        var value = lean[order.first]
        var previous = order.first
        for (i in order) {
            val seconds = abs(samples[i].timeUs - samples[previous].timeUs) / 1e6
            value += (lean[i] - value) * (1 - exp(-seconds / LEAN_SECONDS))
            lean[i] = value
            previous = i
        }
    }
    if (lean.any { it != 0.0 }) {
        pass(samples.indices)
        pass(samples.indices.reversed())
    }
    return samples.mapIndexed { i, sample -> sample.copy(box = sample.box?.copy(lean = lean[i])) }
}

// Samples are in increasing media time. The end of the clip is exclusive.
fun finalPath(samples: List<Sample>, crop: Double, from: Long, to: Long, rate: Int = 30): CropPath {
    val calm = calm(samples)
    val count = maxOf(1, ((to - from) * rate / 1e6).roundToInt())
    val bounds = Array(count) { i ->
        val timeUs = from + (i * 1e6 / rate).roundToLong()
        resample(calm, timeUs)?.let { Bounds(it, crop) }
    }
    val visible = bounds.indices.filter { bounds[it] != null }
    fun constant(x: Double) = CropPath(crop, from, rate, DoubleArray(count) { x })
    if (visible.isEmpty()) return constant((1 - crop) / 2)
    val first = visible.maxOf { bounds[it]!!.a }
    val last = visible.minOf { bounds[it]!!.b }
    if (first <= last) return constant(bounds[visible.first()]!!.centred.coerceIn(first, last))

    val anchors = DoubleArray(count)
    fun hold(indices: List<Int>) {
        var left = bounds[indices.first()]!!.centred
        for (i in indices) {
            val interval = bounds[i]!!
            left = left.coerceIn(interval.a, interval.b)
            anchors[i] += left / 2
        }
    }
    hold(visible)
    hold(visible.asReversed())

    anchors.fill(anchors[visible.first()], 0, visible.first())
    anchors.fill(anchors[visible.last()], visible.last() + 1)
    for ((i, j) in visible.zipWithNext()) {
        for (k in i + 1 until j) {
            anchors[k] = mix(anchors[i], anchors[j], (k - i).toDouble() / (j - i))
        }
    }

    val sigma = 0.18 * rate
    val radius = ceil(3 * sigma).toInt()
    val weights = DoubleArray(2 * radius + 1) {
        val x = (it - radius) / sigma
        exp(-0.5 * x * x)
    }
    val sum = weights.sum()
    val smooth = DoubleArray(count) { i ->
        var total = 0.0
        for (j in weights.indices) {
            total += weights[j] * anchors[(i + j - radius).coerceIn(0, count - 1)]
        }
        val bound = bounds[i]
        (total / sum).coerceIn(bound?.lo ?: 0.0, bound?.hi ?: (1 - crop))
    }
    return CropPath(crop, from, rate, smooth)
}
