// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot

private data class Rect(
    val area: Double, val cx: Double, val cy: Double,
    val w: Double, val h: Double, val ux: Double, val uy: Double,
)

private fun cross(o: Point, a: Point, b: Point) =
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

private fun convexHull(points: List<Point>): List<Point> {
    val pts = points.sortedWith(compareBy({ it.x }, { it.y }))
    if (pts.size <= 2) return pts
    fun chain(sequence: List<Point>): MutableList<Point> {
        val result = mutableListOf<Point>()
        for (p in sequence) {
            while (result.size >= 2 && cross(result[result.size - 2], result.last(), p) <= 0) {
                result.removeAt(result.lastIndex)
            }
            result.add(p)
        }
        result.removeAt(result.lastIndex)
        return result
    }
    return chain(pts) + chain(pts.asReversed())
}

private fun minAreaRect(hull: List<Point>): Rect? {
    if (hull.size == 1) return Rect(0.0, hull[0].x, hull[0].y, 0.0, 0.0, 1.0, 0.0)
    var best: Rect? = null
    for (i in hull.indices) {
        val a = hull[i]
        val b = hull[(i + 1) % hull.size]
        val len = hypot(b.x - a.x, b.y - a.y)
        if (len == 0.0) continue
        val ux = (b.x - a.x) / len
        val uy = (b.y - a.y) / len
        var minU = Double.POSITIVE_INFINITY
        var maxU = Double.NEGATIVE_INFINITY
        var minV = Double.POSITIVE_INFINITY
        var maxV = Double.NEGATIVE_INFINITY
        for (p in hull) {
            val u = p.x * ux + p.y * uy
            val v = -p.x * uy + p.y * ux
            minU = minOf(minU, u)
            maxU = maxOf(maxU, u)
            minV = minOf(minV, v)
            maxV = maxOf(maxV, v)
        }
        val area = (maxU - minU) * (maxV - minV)
        if (best == null || area < best.area) {
            val cu = (minU + maxU) / 2
            val cv = (minV + maxV) / 2
            best = Rect(area, cu * ux - cv * uy, cu * uy + cv * ux, maxU - minU, maxV - minV, ux, uy)
        }
    }
    return best
}

private fun rectCorners(r: Rect, grow: Double = 0.0): Quad {
    val hw = r.w / 2 + grow
    val hh = r.h / 2 + grow
    val pts = listOf(Point(-hw, -hh), Point(hw, -hh), Point(hw, hh), Point(-hw, hh))
        .map { (a, b) -> Point(r.cx + a * r.ux - b * r.uy, r.cy + a * r.uy + b * r.ux) }
        .sortedBy { it.x }
    val left = pts.subList(0, 2).sortedBy { it.y }
    val right = pts.subList(2, 4).sortedBy { it.y }
    return listOf(left[0], right[0], right[1], left[1])
}

private fun pointInPoly(x: Double, y: Double, poly: Quad): Boolean {
    var inside = false
    var j = poly.lastIndex
    for (i in poly.indices) {
        val (xi, yi) = poly[i]
        val (xj, yj) = poly[j]
        if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside
        }
        j = i
    }
    return inside
}

/** Connected components in scan order, minimum-area rectangles, mask score and DB unclip. */
fun dbPostprocess(
    prob: FloatArray, width: Int, height: Int,
    thresh: Double = 0.2, boxThresh: Double = 0.45, unclip: Double = 1.4,
    maxCandidates: Int = 3000, minSize: Int = 3,
): List<DetBox> {
    require(prob.size == width * height)
    val labels = IntArray(prob.size)
    val stack = IntArray(prob.size)
    val out = mutableListOf<DetBox>()
    var nComp = 0
    for (start in prob.indices) {
        if (nComp >= maxCandidates) break
        if (labels[start] != 0 || !(prob[start].toDouble() > thresh)) continue
        val label = ++nComp
        var top = 0
        stack[top++] = start
        labels[start] = label
        val boundary = mutableListOf<Point>()
        while (top > 0) {
            val p = stack[--top]
            val x = p % width
            val y = p / width
            var edge = false
            for (dy in -1..1) {
                for (dx in -1..1) {
                    if (dx == 0 && dy == 0) continue
                    val nx = x + dx
                    val ny = y + dy
                    if (nx !in 0 until width || ny !in 0 until height) {
                        if (dx == 0 || dy == 0) edge = true
                        continue
                    }
                    val q = ny * width + nx
                    if (prob[q].toDouble() > thresh) {
                        if (labels[q] == 0) {
                            labels[q] = label
                            stack[top++] = q
                        }
                    } else if (dx == 0 || dy == 0) {
                        edge = true
                    }
                }
            }
            if (edge) boundary.add(Point(x.toDouble(), y.toDouble()))
        }
        val rect = minAreaRect(convexHull(boundary)) ?: continue
        if (minOf(rect.w, rect.h) < minSize) continue
        val quad = rectCorners(rect)
        val x0 = maxOf(0, floor(quad.minOf { it.x }).toInt())
        val x1 = minOf(width - 1, ceil(quad.maxOf { it.x }).toInt())
        val y0 = maxOf(0, floor(quad.minOf { it.y }).toInt())
        val y1 = minOf(height - 1, ceil(quad.maxOf { it.y }).toInt())
        var sum = 0.0
        var n = 0
        for (y in y0..y1) {
            for (x in x0..x1) {
                if (pointInPoly(x + 0.5, y + 0.5, quad)) {
                    sum += prob[y * width + x]
                    n++
                }
            }
        }
        val score = if (n > 0) sum / n else 0.0
        if (score < boxThresh) continue
        val perimeter = 2 * (rect.w + rect.h)
        val d = if (perimeter > 0) rect.w * rect.h * unclip / perimeter else 0.0
        if (minOf(rect.w, rect.h) + 2 * d < minSize + 2) continue
        out.add(DetBox(rectCorners(rect, d), score))
    }
    return out
}
