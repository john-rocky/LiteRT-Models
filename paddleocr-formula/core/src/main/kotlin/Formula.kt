package io.github.johnrocky.litert.formulareader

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

data class Credit(val text: String, val links: Map<String, String>)

data class Example(
  val id: String,
  val file: String,
  val label: String,
  val box: Box,
  val credit: Credit,
)

object Formula {
  const val prompt = "Formula Recognition:"
  private val scanCredit =
    Credit(
      "Example pages: J. C. Maxwell, A Dynamical Theory of the Electromagnetic Field, Phil. Trans. R. Soc. 155 (1865), public domain, scan from the Internet Archive (jstor-108892).",
      mapOf("Internet Archive (jstor-108892)" to "https://archive.org/details/jstor-108892"),
    )
  val examples =
    listOf(
      Example(
        "maxwell-currents",
        "maxwell1865_p482_lower.png",
        "Maxwell 1865 · equations of currents",
        Box(890, 940, 1250, 1332),
        scanCredit,
      ),
      Example(
        "maxwell-energy",
        "maxwell1865_p486_lower.png",
        "Maxwell 1865 · field energy",
        Box(600, 565, 1610, 695),
        scanCredit,
      ),
      Example(
        "maxwell-plaque",
        "maxwell_plaque_edinburgh.jpg",
        "Maxwell's equations · plaque, Edinburgh",
        Box(150, 60, 650, 500),
        Credit(
          """Photo: "Maxwell's Equations" by Jim Barton, geograph.org.uk/photo/2174943, CC BY-SA 2.0""",
          mapOf(
            "geograph.org.uk/photo/2174943" to "https://www.geograph.org.uk/photo/2174943",
            "CC BY-SA 2.0" to "https://creativecommons.org/licenses/by-sa/2.0/",
          ),
        ),
      ),
    )

  fun clean(raw: String): String {
    val text = raw.trim()
    for ((open, close) in listOf("\\[" to "\\]", "$$" to "$$")) {
      if (text.length >= 4 && text.startsWith(open) && text.endsWith(close))
        return text.substring(2, text.length - 2).trim()
    }
    return raw
  }
}
