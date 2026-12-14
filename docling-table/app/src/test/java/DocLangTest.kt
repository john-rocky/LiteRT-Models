package io.github.johnrocky.litert.tablereader

import java.io.File
import org.junit.Assert.*
import org.junit.Test

class DocLangTest {
  private fun resource(name: String) = javaClass.getResource("/$name")!!.readText()

  @Test
  fun everyMeasuredAnswerProducesTheRenderedCellsAndBothClipboardFormats() {
    for (line in resource("answers.txt").lines().filter { it.isNotEmpty() }) {
      val (id, file) = line.split(' ')
      val raw = resource(file)
      val doc = DocLang()
      raw.forEach { doc.append(it.toString()) }
      doc.finish()
      val tsv = resource("$id.tsv")
      val cells = tsv.lines().map { it.split('\t') }
      assertTrue(file, doc.tableFound)
      assertEquals(file, cells, doc.rows.map { row -> row.map { it.text } })
      assertEquals(file, tsv, doc.tsv())
      assertEquals(file, resource("$id.html"), doc.html())
      System.getenv("TABLE_EVIDENCE")?.let {
        File(it).mkdirs()
        File(it, "$id.tsv").writeText(doc.tsv())
        File(it, "$id.html").writeText(doc.html())
      }
    }
  }

  @Test
  fun incompleteTokensAndPartialRows() {
    val doc = DocLang()
    doc.append("<doclang><ta")
    assertFalse(doc.tableFound)
    doc.append("ble><ched/>First<ch")
    assertTrue(doc.tableFound)
    assertTrue(doc.rows.isEmpty())
    doc.append("ed/>Next")
    assertEquals("First", doc.tsv())
    doc.append("<nl/><fcel/>A<location value=\"1\"/>B<ecel/><nl/><fcel/>Z<nl")
    assertEquals("First\tNext\nAB\t", doc.tsv())
    doc.finish()
    assertEquals("First\tNext\nAB\t\nZ", doc.tsv())
  }

  @Test
  fun spansRowHeadersAndEscaping() {
    val doc = DocLang()
    doc.append("<table><rhed/>A &amp; B<lcel/><ucel/><xcel/><ecel/><nl/><srow/>Sub &lt;one&gt;<nl/></table>")
    doc.finish()
    assertEquals("A & B\t\t\t\t\nSub <one>", doc.tsv())
    assertEquals(setOf("rhed","lcel","ucel","xcel","ecel","srow"), doc.tags)
    assertTrue(doc.html().contains("<th>A &amp; B</th>"))
    assertTrue(doc.html().contains("<td>Sub &lt;one&gt;</td>"))
  }

  @Test
  fun textFallback() {
    val doc = DocLang()
    doc.append("<doclang><paragraph><location value=\"8\"/>One &amp; two</paragraph><paragraph>Next</paragraph></doclang>")
    doc.finish()
    assertFalse(doc.tableFound)
    assertEquals("One & two\nNext", doc.textContent)
    assertTrue(doc.rows.isEmpty())
  }
}
