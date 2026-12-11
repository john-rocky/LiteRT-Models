package io.github.johnrocky.litert.formulareader

import java.io.BufferedInputStream
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.InputStream
import java.io.SequenceInputStream

/**
 * Pillow's convert("RGB") reads JPEG samples without applying an embedded ICC transform. Omit ICC
 * APP2 segments from the Android decoder's input, preserving EXIF and compressed data.
 */
fun sampleStream(original: InputStream): InputStream {
  val buffered = BufferedInputStream(original)
  buffered.mark(2)
  val jpeg = buffered.read() == 0xff && buffered.read() == 0xd8
  buffered.reset()
  if (!jpeg) return buffered
  val source = DataInputStream(buffered)
  val header = ByteArrayOutputStream()
  header.write(source.readUnsignedByte())
  header.write(source.readUnsignedByte())
  while (true) {
    require(source.readUnsignedByte() == 0xff) { "Invalid JPEG marker." }
    var marker = source.readUnsignedByte()
    while (marker == 0xff) marker = source.readUnsignedByte()
    if (marker == 0xda || marker == 0xd9) {
      header.write(0xff)
      header.write(marker)
      return SequenceInputStream(ByteArrayInputStream(header.toByteArray()), source)
    }
    val length = source.readUnsignedShort()
    require(length >= 2) { "Invalid JPEG segment length." }
    val data = ByteArray(length - 2)
    source.readFully(data)
    if (
      marker == 0xe2 &&
        data.size >= 12 &&
        String(data, 0, 12, Charsets.US_ASCII) == "ICC_PROFILE\u0000"
    )
      continue
    header.write(0xff)
    header.write(marker)
    header.write(length ushr 8)
    header.write(length and 255)
    header.write(data)
  }
}
