package com.voiceisolator

import com.voiceisolator.host.Audio
import com.voiceisolator.host.Host
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

class HostTest {
    private val golden = File(requireNotNull(System.getenv("VOICE_GOLDEN")) { "Set VOICE_GOLDEN to the generated corpus" })
    private val inputs = File(requireNotNull(System.getenv("VOICE_INPUTS")) { "Set VOICE_INPUTS to the test inputs directory" })

    private fun npy(file: File, vararg shape: Int): FloatArray {
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0x93, b.get().toInt() and 255)
        assertEquals("NUMPY", ByteArray(5).also { b.get(it) }.toString(Charsets.US_ASCII))
        assertEquals(1, b.get().toInt())
        assertEquals(0, b.get().toInt())
        val header = ByteArray(b.short.toInt() and 65535).also { b.get(it) }.toString(Charsets.US_ASCII)
        assertTrue(header, "'<f4'" in header && "'fortran_order': False" in header)
        val dims = Regex("'shape': \\(([^)]*)\\)").find(header)!!.groupValues[1]
            .split(",").map { it.trim() }.filter { it.isNotEmpty() }.map { it.toInt() }
        assertEquals(shape.toList(), dims)
        val count = dims.reduce(Int::times)
        assertEquals(count * 4,b.remaining())
        return FloatArray(count).also { b.asFloatBuffer().get(it) }
    }

    private fun db(x: FloatArray, ref: FloatArray): Double {
        assertEquals(ref.size,x.size)
        var rr = 0.0
        var xr = 0.0
        for (i in ref.indices) {
            rr += ref[i].toDouble()*ref[i]
            xr += x[i].toDouble()*ref[i]
        }
        val scale = xr / rr
        var error = 0.0
        for (i in ref.indices) error += (x[i] - scale * ref[i]).pow(2)
        return 10 * log10(scale * scale * rr / error)
    }

    @Test fun parityAllClips() {
        var largest = 0f
        var calls = 0
        for (name in listOf("offline_3s","offline_11s") + (1..15).map { "sample_$it" }) {
            val folder = File(golden,name)
            val file = File(inputs,if (name.startsWith("sample")) "demo/$name.wav" else "$name/input.wav")
            val x = Audio.read(file.readBytes())
            assertEquals(48000,x.rate)
            var i = 0
            var maxAbs = 0f
            val voice = Host.enhance(x.mono, { data ->
                val ref = npy(File(folder,"$i-spectrum.npy"),1,801,1025,2)
                for (k in ref.indices) maxAbs = max(maxAbs,abs(data.spectrum[k] - ref[k]))
                assertArrayEquals(npy(File(folder,"$i-valid_frames.npy"),1,801,1,1),data.validFrames,0f)
                npy(File(folder,"${i++}-decoder_raw.npy"),1,1025,801,4)
            })
            assertFalse("Unused window in $name",File(folder,"$i-spectrum.npy").exists())
            val parity = db(voice,npy(File(folder,"publisher.npy"),voice.size))
            println("HOST $name windows=$i max_abs=$maxAbs si_sdr=$parity")
            assertTrue("$name STFT $maxAbs",maxAbs < 1e-3f)
            assertTrue("$name SI-SDR $parity",parity >= 20)
            largest = max(maxAbs,largest)
            calls += i
        }
        assertEquals(27,calls)
        println("STFT_MAX $largest MASKS_EXACT $calls")
    }
    @Test fun audioIO() {
        val samples = floatArrayOf(-1.2f,-1f,-.12345f,0f,.7654321f,1f,1.25f)
        val temp = File.createTempFile("voice-",".wav")
        try {
            Audio.write(temp,samples)
            val result = Audio.read(temp.readBytes())
            assertEquals(Host.rate,result.rate)
            assertArrayEquals(samples,result.mono,0f)
        } finally { temp.delete() }
    }
    @Test fun rateConversionAndMix() {
        for (rate in listOf(44100,16000)) {
            val x = Audio.read(File(golden,"stereo-$rate.wav").readBytes())
            assertEquals(rate,x.rate)
            val referenceMono = npy(File(golden,"mono-$rate.npy"),rate+7)
            assertArrayEquals(referenceMono,x.mono,0f)
            val mono = db(x.mono,referenceMono)
            val resampled = Audio.resample(x.mono,x.rate)
            val value = db(resampled,npy(File(golden,"resampled-$rate.npy"),resampled.size))
            println("RESAMPLE $rate mono=$mono si_sdr=$value")
            assertTrue(mono >= 40 && value >= 40)
        }
    }
    @Test fun shortInputUsesZeroPadding() {
        for (n in listOf(1,480,1024,1025)) {
            val x = FloatArray(n) { 1f }
            val input = Host.stft(x)
            val dc = input.spectrum[0]
            if (n <= 1024) {
                val expected = (0 until n).sumOf { .5 + .5*cos(2*PI*it/2048) }
                assertEquals(expected,dc.toDouble(),1e-3)
            } else assertEquals(1024.0,dc.toDouble(),1e-3)
            assertEquals(n/480+1,input.validFrames.count { it == 1f })
        }
    }
}
