package io.github.johnrocky.whosaidwhat.people

import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin

/** The two graphs of NVIDIA's Nemotron-3-Diarization: a picture of the sound to rows, and rows to who speaks. */
interface PeopleGraphs : AutoCloseable {
  /** mel [104 x 128] -> rows [13 x 512] */
  fun frontend(mel: FloatArray): FloatArray

  /** rows [684 x 512], attention bias [684], position tables [684 x 64] -> [5472 x 8], above 0 = this person speaks */
  fun encoder(rows: FloatArray, bias: FloatArray, cos: FloatArray, sin: FloatArray): FloatArray
}

/** For every 10 ms and each of 8 people, how sure the model is that this person speaks: 0..255, from 128 on it says yes. */
class Activity(val frames: Int, private val sure: ByteArray) {
  fun at(frame: Int, who: Int): Int = if (frame in 0 until frames) sure[frame * MAX_PEOPLE + who].toInt() and 255 else 0

  /** Every stretch in which one person speaks: (first frame, last frame + 1, who), by time. */
  fun stretches(): List<IntArray> {
    val out = mutableListOf<IntArray>()
    for (who in 0 until MAX_PEOPLE) {
      var start = -1
      for (f in 0..frames) {
        val speaks = f < frames && at(f, who) >= 128
        if (speaks && start < 0) start = f
        if (!speaks && start >= 0) {
          out += intArrayOf(start, f, who)
          start = -1
        }
      }
    }
    return out.sortedWith(compareBy({ it[0] }, { it[2] }))
  }

  companion object {
    const val MAX_PEOPLE = 8
    const val FRAMES_PER_SECOND = 100
  }
}

/**
 * Who speaks when in a whole recording. This is the whole-file pass of our diarization sample (john-rocky/LiteRT-Models,
 * nemotron3diar): the sound goes through the graphs in chunks of 27.2 s with 3.2 s of what follows, together with the rows
 * [SpeakerCache] keeps of the people heard so far, so that a person keeps the same number to the end. Here the sound is
 * read piece by piece: an hour of it never lies in memory.
 */
class People(private val graphs: PeopleGraphs, private val mel: MelFrontend, private val silence: FloatArray) {
  private val cosines = FloatArray(ROWS * HEAD)
  private val sines = FloatArray(ROWS * HEAD)

  init {
    // The position tables, in the float32 steps of the original.
    val half = HEAD / 2
    val inverse = FloatArray(half) { 1f / 10000f.pow((2 * it).toFloat() / HEAD) }
    for (p in 0 until ROWS) for (j in 0 until half) {
      val angle = p.toFloat() * inverse[j]
      for (o in intArrayOf(j, half + j)) {
        cosines[p * HEAD + o] = cos(angle)
        sines[p * HEAD + o] = sin(angle)
      }
    }
  }

  /** [read] fills an array with the samples (16 kHz) from a place on, zeros past the end. [onPart] gets 0..1 and may throw to stop. */
  fun listen(samples: Long, read: (Long, FloatArray) -> Unit, onPart: (Float) -> Unit): Activity {
    val valid = (samples / HOP).toInt()
    val frames = valid + 1 // the model's own frame count; the last one is masked
    val total = (frames + PER_ROW - 1) / PER_ROW
    val cache = SpeakerCache(FIFO, UPDATE, silence)
    val sure = ByteArray(valid * Activity.MAX_PEOPLE)
    val window = FloatArray((CHUNK + AHEAD + BLOCK) * HIDDEN) // rows from [start] on
    var have = 0 // rows computed so far, counted from the beginning
    var start = 0
    while (start < total) {
      val end = minOf(start + CHUNK, total)
      val until = minOf(end + AHEAD, total)
      while (have < until) {
        onPart(have.toFloat() / total)
        val count = minOf(BLOCK, total - have)
        block(have / BLOCK, samples, read).copyInto(window, (have - start) * HIDDEN, 0, count * HIDDEN)
        have += count
      }
      val rows = FloatArray(ROWS * HIDDEN)
      val kept = cache.rows(rows)
      val length = kept + until - start
      check(length <= ROWS) { "$length rows" }
      window.copyInto(rows, kept * HIDDEN, 0, (until - start) * HIDDEN)
      val real = BooleanArray(length) { it < kept || (start + it - kept) * PER_ROW < valid }
      val bias = FloatArray(ROWS) { if (it >= length) PAD else if (real[it]) 0f else MASKED }
      val logits = graphs.encoder(rows, bias, cosines, sines)
      cache.update(rows, length, logits, end - start, real)
      val from = kept * PER_ROW * Activity.MAX_PEOPLE
      for (f in start * PER_ROW until minOf(end * PER_ROW, valid)) for (who in 0 until Activity.MAX_PEOPLE) {
        val logit = logits[from + (f - start * PER_ROW) * Activity.MAX_PEOPLE + who]
        val chance = Math.round(SpeakerCache.sigmoid(logit) * 255f)
        sure[f * Activity.MAX_PEOPLE + who] = (if (logit > 0f) maxOf(chance, 128) else minOf(chance, 127)).toByte()
      }
      window.copyInto(window, 0, (end - start) * HIDDEN, (have - start) * HIDDEN) // keep the look-ahead rows
      start = end
    }
    onPart(1f)
    return Activity(valid, sure)
  }

  /** The 13 rows of block [b] (1.04 s of sound), as if the whole recording were one stream. */
  private fun block(b: Int, samples: Long, read: (Long, FloatArray) -> Unit): FloatArray {
    val first = b * MEL_FRAMES
    val lead = if (b == 0) 0 else 2 // two frames earlier: the first samples of a stream are treated differently
    val sound = FloatArray((lead + MEL_FRAMES) * HOP + MelFrontend.N_FFT)
    val from = (first - lead).toLong() * HOP
    read(from, sound)
    mel.reset()
    mel.append(sound, 0, minOf(sound.size.toLong(), samples - from).toInt())
    mel.close()
    val picture = FloatArray(MEL_FRAMES * MelFrontend.N_MELS)
    val count = minOf(MEL_FRAMES.toLong(), samples / HOP - first).toInt() // the frame after the last whole one stays zero
    if (count > 0) mel.frames(lead, count, picture)
    return graphs.frontend(picture)
  }

  companion object {
    private const val HOP = MelFrontend.HOP
    private const val HIDDEN = 512
    private const val HEAD = 64
    private const val PER_ROW = 8 // 10 ms frames in a row
    private const val MEL_FRAMES = 104
    private const val BLOCK = MEL_FRAMES / PER_ROW

    // The whole-file settings of the model: rows in a chunk, rows looked ahead, and the speaker memory's sizes.
    private const val CHUNK = 340
    private const val AHEAD = 40
    private const val FIFO = 40
    private const val UPDATE = 300
    private const val ROWS = 684
    private const val PAD = -32768f
    private const val MASKED = -16384f
  }
}
