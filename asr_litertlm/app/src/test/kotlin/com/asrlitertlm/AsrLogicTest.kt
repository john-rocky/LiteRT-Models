package com.asrlitertlm

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** The parts of the app that run without a phone: answer parsing, transcript matching and the wav helpers. */
class AsrLogicTest {
  @get:Rule val folder = TemporaryFolder()

  @Test
  fun taggedAnswerSplitsLanguageAndText() {
    val answer =
      ModelProfile.QWEN3_ASR_1_7B.parse(
        "language English<asr_text>The small library near the station opens early on weekdays."
      )
    assertEquals(Answer("English", "The small library near the station opens early on weekdays."), answer)
  }

  @Test
  fun taggedAnswerWithLanguageNoneHasNoLanguage() {
    assertEquals(Answer("", "hello"), ModelProfile.CONFUCIUS4_R2T2.parse("language None<asr_text>hello"))
  }

  @Test
  fun answerWithoutTagIsAllText() {
    assertEquals(Answer("", "车站附近的小图书馆"), ModelProfile.QWEN3_ASR_1_7B.parse("  车站附近的小图书馆 "))
  }

  @Test
  fun plainAnswerKeepsTheTagLikeText() {
    // Fun-ASR writes the transcript alone; nothing in it is read as a language tag.
    assertEquals(
      Answer("", "language English<asr_text>x"),
      ModelProfile.FUN_ASR_NANO_2512.parse("language English<asr_text>x"),
    )
  }

  @Test
  fun normalizationDropsPunctuationSpaceAndCase() {
    assertTrue(
      TextMatch.matches(
        "The small library near the station opens early on weekdays. Please return your books to the front desk before you leave.",
        "the small Library near the station opens early on weekdays, please return your books to the front desk before you leave",
      )
    )
    assertTrue(TextMatch.matches("车站附近的小图书馆，在工作日", "车站附近的小图书馆 在工作日。"))
    assertTrue(TextMatch.matches("ＡＢＣ１２３", "abc123")) // NFKC folds full-width forms
  }

  @Test
  fun cerCountsCharacterEdits() {
    // 就 -> 便 and 前台 -> 柜台: two substitutions over 29 characters (punctuation removed).
    val reference = "车站附近的小图书馆在工作日很早就开门。离开之前，请把书还到前台。"
    val hypothesis = "车站附近的小图书馆在工作日很早便开门。离开之前，请把书还到柜台。"
    assertEquals(2.0 / 29.0, TextMatch.cer(reference, hypothesis), 1e-9)
    assertEquals(0.0, TextMatch.cer(reference, reference), 0.0)
    assertEquals(1.0, TextMatch.cer(reference, ""), 0.0)
  }

  @Test
  fun shortWavIsSentAsIs() {
    val wav = tone(seconds = 2.0)
    assertSame(wav, Wav.trimmed(wav, 30.0, folder.newFile("cut.wav")))
  }

  @Test
  fun longWavIsCutAtThirtySeconds() {
    val wav = tone(seconds = 33.6)
    assertEquals(33.6, Wav.seconds(wav), 1e-6)
    val cut = Wav.trimmed(wav, 30.0, folder.newFile("cut.wav"))
    assertEquals(30.0, Wav.seconds(cut), 1e-6)
    val original = Wav.pcm16(wav).data
    val kept = Wav.pcm16(cut).data
    assertTrue(kept.contentEquals(original.copyOf(kept.size)))
  }

  @Test
  fun silenceAndToneLevels() {
    val silence = Wav.levels(ByteArray(32_000))
    assertEquals(-120.0, silence.rmsDbfs, 0.0)
    assertTrue(silence.rmsDbfs < AsrSession.NO_SPEECH_RMS_DBFS)
    val tone = Wav.levels(Wav.pcm16(tone(seconds = 1.0)).data)
    // A sine at half scale: peak about -6 dBFS, RMS about -9 dBFS.
    assertEquals(-6.0, tone.peakDbfs, 0.1)
    assertEquals(-9.0, tone.rmsDbfs, 0.1)
    assertFalse(tone.rmsDbfs < AsrSession.NO_SPEECH_RMS_DBFS)
  }

  private fun tone(seconds: Double, rate: Int = 16_000): File {
    val samples = (seconds * rate).toInt()
    val pcm = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
    for (i in 0 until samples) pcm.putShort((16384 * sin(2 * Math.PI * 440 * i / rate)).toInt().toShort())
    return folder.newFile().also { Wav.writeMono16(it, pcm.array(), rate) }
  }
}
