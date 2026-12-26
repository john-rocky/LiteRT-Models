package io.github.johnrocky.whosaidwhat.speech

import io.github.johnrocky.whosaidwhat.Word
import org.json.JSONObject

/** The word pieces of the speech model, from its tokenizer.json. */
class Vocabulary(tokenizer: String) {
  private val pieces: Array<String>
  private var begin = true

  init {
    val table = JSONObject(tokenizer).getJSONObject("model").getJSONObject("vocab")
    pieces = Array(table.length()) { "" }
    for (piece in table.keys()) pieces[table.getInt(piece)] = piece
  }

  /** Adds tokens to the words written so far. A piece with the mark ▁ in front, or after one that is only the mark, begins a word. */
  fun write(tokens: List<EmittedToken>, words: MutableList<Word>) {
    for (token in tokens) {
      val piece = pieces.getOrElse(token.id) { "" }
      if (piece.isEmpty() || piece.startsWith("<") && piece.endsWith(">")) continue // <unk> and the marks of the languages
      val start = token.frame * SpeechModel.SECONDS_PER_FRAME
      val end = start + SpeechModel.SECONDS_PER_FRAME
      val text = piece.trimStart('▁')
      if (text.length < piece.length) begin = true
      if (text.isEmpty()) continue
      // The full stop often comes late, when the next person already speaks: it does not make its word longer.
      val spoken = text.any { it.isLetterOrDigit() }
      if (begin) words += Word(text, start, end, -1) else words[words.size - 1] = words.last().let { Word(it.text + text, it.start, if (spoken) end else it.end, it.who) }
      begin = false
    }
  }
}
