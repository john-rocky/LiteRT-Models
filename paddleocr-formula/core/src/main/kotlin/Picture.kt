package io.github.johnrocky.litert.formulareader

import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.OutputStream
import java.util.zip.CRC32
import java.util.zip.DeflaterOutputStream
import kotlin.math.round

/** prep_ref.py after EXIF transpose. Stream RGB rows to keep the square canvas off the heap. */
object Picture {
  fun writePng(image: Raster, box: Box, destination: OutputStream) {
    box.checkBounds(image.width, image.height)
    val longer = maxOf(box.width, box.height)
    val border = maxOf(40, round(0.04 * longer).toInt())
    val side = longer + 2 * border
    val left = (side - box.width) / 2
    val top = (side - box.height) / 2
    val out = DataOutputStream(destination)
    out.write(byteArrayOf(-119, 80, 78, 71, 13, 10, 26, 10))
    fun chunk(type: String, bytes: ByteArray, offset: Int = 0, length: Int = bytes.size) {
      val name = type.toByteArray(Charsets.US_ASCII)
      val crc =
        CRC32().apply {
          update(name)
          update(bytes, offset, length)
        }
      out.writeInt(length)
      out.write(name)
      out.write(bytes, offset, length)
      out.writeInt(crc.value.toInt())
    }
    val header = ByteArrayOutputStream()
    DataOutputStream(header).use {
      it.writeInt(side)
      it.writeInt(side)
      it.write(byteArrayOf(8, 2, 0, 0, 0)) // 8-bit RGB, standard compression, no interlace
    }
    chunk("IHDR", header.toByteArray())
    val blocks =
      object : OutputStream() {
        override fun write(b: Int) = write(byteArrayOf(b.toByte()))

        override fun write(b: ByteArray, off: Int, len: Int) = chunk("IDAT", b, off, len)
      }
    val white = ByteArray(1 + 3 * side) { -1 }.also { it[0] = 0 } // PNG filter None
    val row = white.copyOf()
    DeflaterOutputStream(blocks).use { data ->
      repeat(top) { data.write(white) }
      for (y in box.top until box.bottom) {
        var index = 1 + left * 3
        for (x in box.left until box.right) {
          val pixel = image.pixels[y * image.width + x]
          val r = pixel ushr 16 and 255
          val g = pixel ushr 8 and 255
          val b = pixel and 255
          val luma = ((19595 * r + 38470 * g + 7471 * b + 32768) ushr 16).toByte()
          repeat(3) { row[index++] = luma }
        }
        data.write(row)
      }
      repeat(side - top - box.height) { data.write(white) }
    }
    chunk("IEND", byteArrayOf())
    out.flush()
  }
}
