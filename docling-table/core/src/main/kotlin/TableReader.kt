package io.github.johnrocky.litert.tablereader

data class Box(val left: Int, val top: Int, val right: Int, val bottom: Int) {
  val width
    get() = right - left

  val height
    get() = bottom - top

  fun checkBounds(w: Int, h: Int): Box = apply {
    require(left >= 0 && top >= 0 && right <= w && bottom <= h && width > 0 && height > 0) {
      "Crop must be inside the oriented picture."
    }
  }

  fun coordinates() = listOf(left, top, right, bottom)

  companion object {
    fun parse(text: String): Box {
      val values = text.split(',').map { it.trim().toInt() }
      require(values.size == 4) { "Crop needs four coordinates." }
      return Box(values[0], values[1], values[2], values[3])
    }
  }
}

data class Example(val id: String, val label: String) {
  val file get() = "$id.png"
}

object TableReader {
  const val prompt = "<doclang>"
  val examples = listOf(
    Example("shift-week", "Shifts"),
    Example("lab-results", "Lab results"),
    Example("price-list", "Price list"),
  )
}
