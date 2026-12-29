package io.github.johnrocky.followcrop

import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES20 as GL
import android.os.SystemClock
import android.util.Log
import androidx.media3.common.VideoFrameProcessingException
import androidx.media3.common.util.GlProgram
import androidx.media3.common.util.GlUtil
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.BaseGlShaderProgram
import androidx.media3.effect.GlEffect
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

const val LIMIT_US = 60_000_000L

class Tap(val x: Float, val y: Float, val timeUs: Long, val atMs: Long = SystemClock.elapsedRealtime())
class Frame(val tap: Tap, val timeUs: Long, val found: Boolean, val sample: Sample?, val stats: String?)

@UnstableApi
class FollowEffect(
    val width: Int, val height: Int, val gap: Int,
    val onSize: (Int, Int) -> Unit,
    val onFrame: (Frame) -> Unit
) : GlEffect {
    @Volatile var requested: Tap? = null
    var shownUs = 0L

    // How bright paper is in an HDR video, where 1 is the brightest light its format knows.
    @Volatile var white = 0.26f

    // Where the tall view lies when the wide one above it is so high: left, top, width, height.
    fun tall(wide: Int): FloatArray {
        val top = wide + gap
        val high = (height - top).coerceIn(1, width * 16 / 9)
        val across = (high * 9f / 16).roundToInt().coerceAtLeast(1)
        return floatArrayOf((width - across) / 2f, top.toFloat(), across.toFloat(), high.toFloat())
    }

    override fun toGlShaderProgram(context: Context, useHdr: Boolean): BaseGlShaderProgram =
        try {
            Preview(this, useHdr)
        } catch (e: Exception) {
            Log.e(TAG, "Creating preview", e)
            throw VideoFrameProcessingException.from(e)
        }
}

private class Run(val tap: Tap, crop: Double) {
    val path = LivePath(crop)
    var left = (1 - crop) / 2
    var box: Box? = null
    var lastUs = -1L
    var lastTrackMs = -1L
    var frames = 0
    var tracked = 0
    private val track = DoubleArray(24)
    private val draw = DoubleArray(24) // with the tracking in it

    fun shouldTrack(timeUs: Long): Boolean {
        lastUs = timeUs
        frames++
        if (tracked == 0) return true
        // Every picture, as long as that leaves a tenth of the time free. Else every second one, and so on.
        val passedMs = (timeUs - tap.timeUs) / 1000 - lastTrackMs
        return passedMs > 0 && 0.9 * passedMs >= median(draw.copyOf(minOf(tracked, draw.size)))
    }

    fun record(trackMs: Double, drawMs: Double): String? {
        track[tracked % track.size] = trackMs
        draw[tracked % draw.size] = drawMs
        tracked++
        if (tracked == 1) {
            val delay = SystemClock.elapsedRealtime() - tap.atMs
            Log.i(TAG, "tap at ${tap.x} ${tap.y}, first followed frame after $delay ms")
        }
        if (tracked % track.size != 0) return null
        return "track median ${median(track).roundToInt()} ms, draw median ${median(draw).roundToInt()} ms, " +
            "tracked $tracked of $frames frames"
    }

    private fun median(times: DoubleArray) = times.sorted().let { (it[(it.size - 1) / 2] + it[it.size / 2]) / 2 }
}

@UnstableApi
private class Preview(private val effect: FollowEffect, private val hdr: Boolean) : BaseGlShaderProgram(hdr, 3) {
    private val small = shader(READBACK)
    private val screen = shader(SCREEN)
    private val output = IntArray(1)
    private val mask = GlUtil.createTexture(1, 1, false)
    private var maskWidth = 1
    private var maskHeight = 1
    private var texture = 0
    private var fbo = 0
    private var rows = 0
    private var crop = 0.0
    private lateinit var pixels: ByteBuffer
    private lateinit var bitmap: Bitmap
    private var image: MPImage? = null
    private var armed = effect.requested
    private var run: Run? = null

    private fun shader(fragment: String) = GlProgram(VERTEX, fragment).apply {
        setBufferAttribute("position", GlUtil.getNormalizedCoordinateBounds(), 4)
    }

    override fun configure(inputWidth: Int, inputHeight: Int): Size {
        val aspect = inputHeight.toDouble() / inputWidth
        val wide = (effect.width * aspect).roundToInt()
        effect.onSize(inputWidth, inputHeight)
        crop = (aspect * 9 / 16).coerceAtMost(1.0)
        screen.setFloatsUniform("size", floatArrayOf(effect.width.toFloat(), effect.height.toFloat()))
        screen.setFloatUniform("wide", wide.toFloat())
        screen.setFloatUniform("crop", crop.toFloat())
        screen.setFloatsUniform("tall", effect.tall(wide))
        releaseCopy()
        rows = (640 * aspect).roundToInt().coerceIn(1, 640)
        texture = GlUtil.createTexture(640, rows, false)
        fbo = GlUtil.createFboForTexture(texture)
        pixels = ByteBuffer.allocateDirect(640 * rows * 4).order(ByteOrder.nativeOrder())
        bitmap = Bitmap.createBitmap(640, rows, Bitmap.Config.ARGB_8888)
        image = BitmapImageBuilder(bitmap).build()
        return Size(effect.width, effect.height)
    }

    override fun flush() {
        super.flush()
        // A position reset flushes the graph. Never let queued pre-seek frames claim a tap.
        armed = effect.requested
        if (run?.tap !== armed) run = null
    }

    override fun drawFrame(inputTexId: Int, presentationTimeUs: Long) {
        try {
            draw(inputTexId, presentationTimeUs)
        } catch (e: Exception) {
            Log.e(TAG, "Drawing preview", e)
            throw VideoFrameProcessingException.from(e, presentationTimeUs)
        }
    }

    private fun draw(input: Int, us: Long) {
        val start = System.nanoTime()
        val tap = armed
        if (tap != null && tap === effect.requested && run == null && us / 1000 == tap.timeUs / 1000) {
            run = Run(tap, crop)
        }
        val active = run?.takeIf { it.tap === effect.requested }
        var sample: Sample? = null
        var trackMs = 0.0
        val newFrame = active != null && us > active.lastUs && us - active.tap.timeUs < LIMIT_US
        if (active != null && newFrame && active.shouldTrack(us)) {
            read(input)
            val before = System.nanoTime()
            // MediaCodecVideoRenderer subtracts the initial stream start via the graph's buffer
            // adjustment. A seek keeps composition time, so subtract the tap for tracker time.
            active.lastTrackMs = (us - active.tap.timeUs) / 1000
            val box = Follower.track(checkNotNull(image), active.lastTrackMs,
                active.tap.x, active.tap.y, crop, ::upload)
            trackMs = (System.nanoTime() - before) / 1e6
            sample = Sample(us, box)
            active.box = box
            active.left = active.path.update(sample)
        } else if (active != null && newFrame) active.left = active.path.glide(us)
        val found = active?.box != null
        screen.setFloatUniform("left", active?.left?.toFloat() ?: -1f)
        screen.setIntUniform("found", if (found) 1 else 0)
        // An HDR picture comes in linear light of BT.2020. What is drawn on it has to be in the same.
        val white = if (hdr) effect.white else 1f
        screen.setFloatsUniform("cyan", (if (hdr) CYAN_HDR else CYAN).map { it * white }.toFloatArray())
        screen.setFloatsUniform("yellow", (if (hdr) YELLOW_HDR else YELLOW).map { it * white }.toFloatArray())
        screen.setSamplerTexIdUniform("mask", mask, 1)
        render(screen, input)
        if (active != null && newFrame) {
            val stats = sample?.let { active.record(trackMs, (System.nanoTime() - start) / 1e6) }
            effect.onFrame(Frame(active.tap, us, found, sample, stats))
        }
    }

    private fun read(input: Int) {
        GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING, output, 0)
        try {
            GlUtil.focusFramebufferUsingCurrentContext(fbo, 640, rows)
            small.setFloatUniform("hdrWhite", if (hdr) effect.white else 0f)
            render(small, input)
            pixels.clear()
            GL.glReadPixels(0, 0, 640, rows, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels)
            GlUtil.checkGlError()
            pixels.rewind()
            bitmap.copyPixelsFromBuffer(pixels)
        } finally {
            GlUtil.focusFramebufferUsingCurrentContext(output[0], effect.width, effect.height)
        }
    }

    private fun upload(data: ByteBuffer, width: Int, height: Int) {
        GL.glBindTexture(GL.GL_TEXTURE_2D, mask)
        if (width != maskWidth || height != maskHeight) {
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, width, height, 0,
                GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data)
            maskWidth = width
            maskHeight = height
        } else {
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, width, height,
                GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data)
        }
        GlUtil.checkGlError()
    }

    private fun render(program: GlProgram, input: Int) {
        program.use()
        program.setSamplerTexIdUniform("video", input, 0)
        program.bindAttributesAndUniforms()
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GlUtil.checkGlError()
    }

    private fun releaseCopy() {
        image?.close()
        image = null
        if (fbo != 0) GlUtil.deleteFbo(fbo)
        if (texture != 0) GlUtil.deleteTexture(texture)
    }

    override fun release() {
        try {
            releaseCopy()
            GlUtil.deleteTexture(mask)
            small.delete()
            screen.delete()
        } finally {
            super.release()
        }
    }
}

private val CYAN = floatArrayOf(0f, 1f, 1f)
private val CYAN_HDR = floatArrayOf(0.37f, 0.93f, 0.98f)
private val YELLOW = floatArrayOf(1f, 0.87f, 0.22f)
private val YELLOW_HDR = floatArrayOf(0.87f, 0.74f, 0.12f)

private const val VERTEX = """
attribute vec4 position;
varying vec2 uv;
void main() {
    gl_Position = position;
    uv = position.xy * 0.5 + 0.5;
}
"""

// glReadPixels starts at the bottom. Put the top of the image there.
private const val READBACK = """
precision highp float;
varying vec2 uv;
uniform sampler2D video;
uniform float hdrWhite;
void main() {
    vec3 c = texture2D(video, vec2(uv.x, 1.0 - uv.y)).rgb;
    if (hdrWhite > 0.0) {
        mat3 to709 = mat3(1.6605,-0.1246,-0.0182, -0.5876,1.1329,-0.1006, -0.0728,-0.0083,1.1187);
        c = max(to709 * c, 0.0);
        c = pow(c / (c + 0.38 * hdrWhite), vec3(1.0 / 2.2));
    }
    gl_FragColor = vec4(c, 1.0);
}
"""

private const val SCREEN = """
precision highp float;
varying vec2 uv;
uniform sampler2D video;
uniform sampler2D mask;
uniform vec2 size;
uniform float wide, left, crop;
uniform vec4 tall;
uniform vec3 cyan, yellow;
uniform int found;

vec3 source(vec2 p) { return texture2D(video, vec2(p.x, 1.0 - p.y)).rgb; }
float hit(vec2 p) { return texture2D(mask, p).r; }

void main() {
    vec2 pixel = vec2(uv.x, 1.0 - uv.y) * size;
    vec3 color = vec3(0.0); // the app covers what lies around the two pictures
    float line = size.x / 300.0;
    if (pixel.y < wide) {
        vec2 p = pixel / vec2(size.x, wide);
        color = source(p);
        if (left >= 0.0) {
            if (found == 1) {
                vec2 d = line / vec2(size.x, wide);
                vec2 x = vec2(d.x, 0.0), y = vec2(0.0, d.y);
                float m = hit(p);
                float edge = max(max(abs(m-hit(p+x)),abs(m-hit(p-x))),
                                 max(abs(m-hit(p+y)),abs(m-hit(p-y))));
                color = mix(color, cyan, max(0.4*m,smoothstep(0.1,0.65,edge)));
            }
            float side = min(p.x-left, left+crop-p.x) * size.x;
            if (side < 0.0) color *= 0.55;
            else if (min(side, min(pixel.y,wide-pixel.y)) < 2.0 * line) color = yellow;
        }
    } else {
        vec2 q = pixel - tall.xy;
        vec2 edge = min(q, tall.zw - q);
        if (left >= 0.0 && min(edge.x, edge.y) >= 0.0)
            color = source(vec2(left + crop*q.x/tall.z, q.y/tall.w));
    }
    gl_FragColor = vec4(color,1.0);
}
"""
