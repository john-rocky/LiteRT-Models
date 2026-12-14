package io.github.johnrocky.litert.formulareader

import org.junit.Assert.*
import org.junit.Test

class ExampleTest {
  @Test
  fun creditsFollowTheirExamples() {
    val (currents, energy) = Formula.examples
    assertEquals(
      listOf("maxwell-currents", "maxwell-energy"),
      Formula.examples.map { it.id },
    )
    assertEquals(
      "Example pages: J. C. Maxwell, A Dynamical Theory of the Electromagnetic Field, Phil. Trans. R. Soc. 155 (1865), public domain, scan from the Internet Archive (jstor-108892).",
      currents.credit.text,
    )
    assertEquals(currents.credit, energy.credit)
    assertEquals(
      "https://archive.org/details/jstor-108892",
      energy.credit.links["Internet Archive (jstor-108892)"],
    )
  }

  @Test
  fun takeTimeLabel() {
    assertNull(readTimeLabel(1234, false))
    assertEquals("Read in 1.23 s · on this phone · offline", readTimeLabel(1234, true))
  }
}
