package com.johnrocky.photosearch

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.abs
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

private val work = File(requireNotNull(System.getProperty("photo.work")))

private fun little(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

private fun data(size: Int) = ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN)

private fun File.publishTensor(bytes: ByteArray) {
    val temporary = Files.createTempFile(parentFile.toPath(), name, ".part")
    try {
        Files.write(temporary, bytes)
        Files.move(
            temporary,
            toPath(),
            StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING,
        )
    } finally {
        Files.deleteIfExists(temporary)
    }
}

class TokenTest {
    @Test
    fun lockedPhrasesAndFiveChecks() {
        val tokenizer = PhotoTokenizer(File(work, "tokenizer.json"))
        val queries = File(work, "queries.tsv").readLines()
        assertEquals(45, queries.size)
        for (row in queries) {
            val (key, phrase) = row.split('\t')
            val caption = Caption(tokenizer.encode(phrase))
            val actual = data(288)
            actual.asIntBuffer().put(caption.tokens).put(caption.mask)
            assertArrayEquals(key, File(work, "reference/$key.tokens").readBytes(), actual.array())
            File(work, "inputs/$key.tokens").publishTensor(actual.array())
        }
        println("45/45 token ID and mask arrays byte-identical")
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class InputTest {
    @Test
    fun decodeAndPrepareGallery() {
        val photos = File(work, "reference-photos.tsv").readLines()
        val directory = File(File(work, "photo-directory.txt").readText().trim())
        val errors = mutableListOf<Double>()
        val report = File(work, "pixels.tsv")
        report.writeText(
            "id\tmax_abs_pixel\tpatch_differences\trow_mask_differences\tsource_differences\n"
        )
        for (row in photos) {
            val (id, expectedSha) = row.split('\t')
            val source = File(directory, "$id.jpg")
            assertEquals(id, expectedSha, source.inputStream().use(::sha256))
            val f = source.inputStream().use(::decodeFrame)
            val bytes = data(f.pixels.size + 2048 + f.sources.size)
            bytes.asFloatBuffer().put(f.pixels)
            bytes.position(f.pixels.size * 4)
            bytes.asIntBuffer().put(f.patch).put(f.rowMask).put(f.sources)
            File(work, "inputs/$id.frame").publishTensor(bytes.array())
            val ref = File(work, "reference/$id.frame")
            if (!ref.exists()) continue
            val expected = little(ref.readBytes())
            var max = 0.0
            for (pixel in f.pixels) max = maxOf(max, abs(pixel - expected.float).toDouble())
            for (v in f.patch + f.rowMask + f.sources) assertEquals("mask/row $id", expected.int, v)
            assertFalse(expected.hasRemaining())
            val tags = FloatArray(256 * 1024) { (it + 1).toFloat() }
            val packed = f.poolInput(tags)
            for (i in packed.indices) {
                val value =
                    if (i / 1024 < f.sources.size) tags[f.sources[i / 1024] * 1024 + i % 1024]
                    else 0f
                if (packed[i] != value) fail("Packed row mismatch $id at $i")
            }
            errors += max
            report.appendText("$id\t$max\t0\t0\t0\n")
        }
        assertTrue(errors.size >= 10)
        println(
            "Native Android decode and area resize: max abs pixel = ${errors.max()}, ${errors.size} photos; all patch and row masks match."
        )
        // If the JPEG decoders differ, compare the photo vectors instead of the pixels.
        assertTrue("pixel tolerance 0.001", errors.all { it <= 1e-3 })
    }
}
