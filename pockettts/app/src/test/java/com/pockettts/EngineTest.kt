package com.pockettts

import java.io.File
import java.util.zip.CRC32
import org.junit.Assert.*
import org.junit.Test

class EngineTest {
    private val dir = File(
        System.getProperty("pocket.models")
            ?: "../model"
    )

    @Test
    fun tokens() {
        val tokenizer = PocketTts.Tokenizer(File(dir, "pt_tokenizer.tsv"))

        fun case(s: String, words: Int, vararg ids: Int) {
            val parts = tokenizer.chunks(s)
            assertEquals(s, ids.toList().chunked(50), parts.map { it.ids })
            if (parts.isNotEmpty()) assertEquals(s, words, parts.last().words)
        }

        // from chunks() of pocket_speak.py
        case("Hi.", 1, 1445,263)
        case("123.45 costs \$7!", 3, 260,341,365,450,263,487,437,1649,261,1124,579,682)
        case("He said, \"Hello!\"", 3, 414,425,262,694,1356,516,589,3181)
        case("“Don’t.” ‘Why?’", 2, 694,797,449,264,274,1447,260,264,1563,1073,292,264)
        case("Café déjà vu.", 3, 1130,601,745,772,745,1000,2112,1451,483,263)
        case("Cafe\u0301\tnaïve", 2, 1130,601,745,913,199,179,314,263)
        case("🙂 🚀", 2, 260,244,163,157,134,260,244,163,158,132,263)
        case("", 0)
        case("  \n\t ", 0)
        case("ＡＢＣ ① ½", 3, 383,3464,260,341,260,341,230,133,136,365,263)
        case("One.  Two?\nThree!", 3, 1064,263,2995,292,3784,682)
        case("don’t go", 2, 1201,264,274,350,263)
        case("(wait) -", 1, 260,44,1563,1537,274,45,263)
        case("She said “no”,", 3, 638,425,694,717,3877,263)
        case("it ends at 5 p.m.,", 5, 333,564,261,309,260,437,324,263,283,263)
        case(List(60) { "the" }.joinToString(" "), 60, 364, *IntArray(59) { 265 }, 263)

        assertEquals(
            listOf(49 to 48, 2 to 1),
            tokenizer.chunks("the ".repeat(47) + ". Hi.").map { it.ids.size to it.words }
        )
    }

    // Python zlib.crc32 over little-endian float32 bytes.
    private fun crc(a: FloatArray): Long {
        val sum = CRC32()
        for (f in a) repeat(4) {
            sum.update(f.toRawBits() ushr (8 * it))
        }
        return sum.value
    }

    @Test
    fun noise() {
        fun case(seed: Int, vararg wanted: Long) {
            val a = PocketTts.Random(seed)
            val b = PocketTts.Random(seed)
            val normal = FloatArray(2011) { a.normal() }
            val noise = FloatArray(2011) { b.noise() }

            assertEquals(wanted.toList(), listOf(normal, noise).flatMap {
                listOf(crc(it.copyOf(64)), crc(it.copyOfRange(2000, 2011)))
            })
        }

        case(0, 3310796703, 4066148985, 2952107771, 4102882917)
        case(1, 914388482, 2319868387, 1047701250, 3857503549)
        case(12345, 2737620905, 1030841287, 3572873611, 3125851210)
    }

    @Test
    fun split() {
        for (n in 1..50) {
            var left = n
            val calls = mutableListOf<Int>()
            while (left > 0) {
                val p = PocketTts.Block.width(left)
                calls.add(p)
                left -= minOf(left, p)
            }
            val tail = n % 8
            val expected = List(n / 32) { 32 } + List(n % 32 / 8) { 8 } +
                if (tail >= 4) listOf(8) else List(tail) { 1 }
            assertEquals("n=$n", expected, calls)
        }
        assertEquals(1, PocketTts.Block.width(0))
    }

    @Test
    fun prefill() {
        // pocket_speak.layout positions and zlib.crc32(mask.tobytes()).
        fun case(pos: Int, cap: Int, count: Int, expected: Long, vararg at: Int) {
            val b = PocketTts.Block(cap, at.size)
            b.set(0, at.size)
            b.set(pos, count)
            assertArrayEquals(at, b.positions)
            assertEquals(expected, crc(b.mask))
        }
        case(127, 128, 1, 2051747754, 127)
        case(0, 128, 4, 3800260433, 0,1,2,3,3,3,3,3)
        case(123, 128, 5, 2770190870, 123,124,125,126,127,127,127,127)
        case(126, 256, 5, 1723531588, 126,127,128,129,130,130,130,130)
        case(508, 512, 4, 519412772, 508,509,510,511,511,511,511,511)
        case(133, 256, 17, 1408854145,
             133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,
             149,149,149,149,149,149,149,149,149,149,149,149,149,149,149,149)
        case(255, 512, 32, 3711194106, *(255..286).toList().toIntArray())
    }

    @Test
    fun decoder() {
        val w = PocketTts.Window(File(dir, "pt_rope_f32.bin"))

        fun case(j: Int, at: Int, cos: Long, sin: Long, mask: Long) {
            val shift = w.set(j - w.base(j))
            assertEquals(at == 256, shift)
            assertArrayEquals(intArrayOf(0,0,at,0), w.start)
            assertEquals(
                listOf(cos, sin, mask),
                listOf(crc(w.cos), crc(w.sin), crc(w.mask))
            )
        }

        case(0, 0, 811604630, 3601782044, 3847421432)
        case(1, 16, 2722045170, 2340721238, 178209799)
        case(19, 304, 1712986163, 954630849, 3150495975)
        case(20, 256, 856077237, 3075900393, 3058785570)
        case(32, 256, 1758775643, 2317244326, 3058785570)
        case(64, 256, 1758775643, 2317244326, 3058785570)
        case(65, 272, 269726400, 3479326150, 2915252087)
        case(96, 256, 1758775643, 2317244326, 3058785570)
    }
}
