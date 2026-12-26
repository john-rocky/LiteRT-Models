// Ported from litert-ocr (Apache-2.0). See LICENSE at the project root.
package io.github.johnrocky.textfinder.ocr

const val CUT_HINT = "Image decoders differ on such a file (some read the part that arrived, others reject it); either way, text in the missing part is not read. Pass the complete file."

private fun ByteArray.u(i: Int) = this[i].toInt() and 255
private val IEND = intArrayOf(0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82)

fun cutShort(b: ByteArray): String? {
    val png = b.size > 8 && b.u(0) == 0x89 && b.u(1) == 0x50 && b.u(2) == 0x4e && b.u(3) == 0x47
    val jpeg = b.size > 3 && b.u(0) == 0xff && b.u(1) == 0xd8 && b.u(2) == 0xff
    return when {
        png && !pngComplete(b) -> "This PNG file ends before its IEND chunk (${b.size} bytes): it was cut short, as by an interrupted download."
        jpeg && !jpegComplete(b) -> "This JPEG file ends before its end marker (${b.size} bytes): it was cut short, as by an interrupted download."
        else -> null
    }
}

private fun pngComplete(b: ByteArray): Boolean {
    if (b.size >= 12 && IEND.indices.all { b.u(b.size - 12 + it) == IEND[it] }) return true
    var o = 8
    while (o.toLong() + 8 <= b.size) {
        val len = (b.u(o).toLong() shl 24) + (b.u(o + 1) shl 16) + (b.u(o + 2) shl 8) + b.u(o + 3)
        val end = o + 12L + len
        if (b.u(o + 4) == 0x49 && b.u(o + 5) == 0x45 && b.u(o + 6) == 0x4e && b.u(o + 7) == 0x44) {
            return end <= b.size
        }
        if (end > b.size) return false
        o = end.toInt()
    }
    return false
}

private fun jpegComplete(b: ByteArray): Boolean {
    val n = b.size
    if (b.u(n - 2) == 0xff && b.u(n - 1) == 0xd9) return true
    var o = 2
    while (o < n) {
        if (b.u(o) != 0xff) return true
        while (o + 1 < n && b.u(o + 1) == 0xff) o++
        if (o + 1 >= n) return false
        val m = b.u(o + 1)
        if (m == 0xd9) return true
        if (m in 0xd0..0xd7 || m == 0x01) {
            o += 2
            continue
        }
        if (o.toLong() + 4 > n) return false
        val end = o + 2L + ((b.u(o + 2) shl 8) or b.u(o + 3))
        if (end > n) return false
        o = end.toInt()
        if (m == 0xda) {
            while (o + 1 < n && !(b.u(o) == 0xff && b.u(o + 1) != 0x00 && b.u(o + 1) !in 0xd0..0xd7)) o++
            if (o + 1 >= n) return false
        }
    }
    return false
}
