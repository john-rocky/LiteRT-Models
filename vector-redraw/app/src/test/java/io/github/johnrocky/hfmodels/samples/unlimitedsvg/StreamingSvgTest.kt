package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingSvgTest {
  @Test
  fun cutMidAttribute() {
    val parser = StreamingSvg()
    parser.append("<svg viewBox='0 0 100 100'><rect width='2")
    assertEquals(0, parser.shapeCount)
    parser.append("0' height='30' fill='#ff")
    assertEquals(0, parser.shapeCount)
    parser.append("0000'/>")
    assertEquals(1, parser.shapeCount)
    assertEquals("#ff0000", parser.snapshot.shapes.single().element.attributes["fill"])
    assertFalse(parser.complete)
    parser.append("</svg>")
    assertTrue(parser.complete)
  }

  @Test
  fun cutMidPathAndMidTag() {
    val parser = StreamingSvg()
    parser.append("<svg><g transform='translate(10 3)'><pa")
    assertEquals(0, parser.shapeCount)
    parser.append("th d='M0 0 C 3 4 5")
    assertEquals(0, parser.shapeCount)
    parser.append(" 6 7 8 Z'/")
    assertEquals(0, parser.shapeCount)
    parser.append("><circle r='5'></cir")
    assertEquals(1, parser.shapeCount)
    parser.append("cle><line x1='0' x2='1' /></g></svg>")
    assertEquals(listOf("path", "circle", "line"), parser.snapshot.shapes.map { it.element.name })
    assertEquals(listOf("svg", "g"), parser.snapshot.shapes.first().parents.map { it.name })
    assertTrue(parser.complete)
  }

  @Test
  fun everyCharacterCanBeASeparateChunk() {
    val svg = """<svg xmlns="http://www.w3.org/2000/svg"><!-- > <path/> --><g fill="red"><polygon points="0,0 1,1 0,1"/><ellipse rx="4" ry="2"/><polyline points="1,1 4,3" /></g></svg>"""
    val parser = StreamingSvg()
    for (c in "Here is the SVG:\n```xml\n$svg\n```") parser.append(c.toString())
    assertEquals(svg, parser.document().text)
    assertEquals(listOf("polygon", "ellipse", "polyline"), parser.snapshot.shapes.map { it.element.name })
  }

  @Test
  fun namedGroupAppearsWithFirstCompleteShapeEvenBeforeGroupCloses() {
    val parser = StreamingSvg()
    parser.append("<svg><g id='background'><rect width='100'/></g><g id='house-")
    assertEquals(1, parser.shapeCount)
    assertTrue(parser.snapshot.newGroupLabels(0).isEmpty())

    parser.append("walls'><path d='M0 0H10")
    assertEquals(1, parser.shapeCount)
    assertTrue(parser.snapshot.newGroupLabels(1).isEmpty())
    parser.append("V10Z'/>")
    val first = parser.snapshot
    val (group, shape) = first.newGroupLabels(1).single()
    assertEquals("house-walls", group.groupName)
    assertEquals("house walls", group.groupLabel)
    assertEquals(first.shapes.last(), shape)
    assertFalse(parser.complete)

    parser.append("<rect width='4'/></g><g id='roof'><polygon points='0,0 5,5 10,0'/></g></svg>")
    val final = parser.document().snapshot
    assertEquals(listOf("roof"), final.newGroupLabels(first.shapes.size).map { it.first.groupName })
    assertEquals(listOf("house-walls", "roof"), final.newGroupLabels(0).map { it.first.groupName })
    assertTrue(final.newGroupLabels(final.shapes.size).isEmpty())
    assertEquals("house-walls", final.selectionFor(final.shapes[2]).element.groupName)
  }

  @Test
  fun eitherShapeSelectsAllMembersOfItsPart() {
    val parser = StreamingSvg()
    parser.append("""<svg><g id="mainsail"><path d="M0 0H10Z"/><g transform="scale(2)"><circle r="3"/></g></g><g id="mast"><rect width="2"/></g><circle r="1"/></svg>""")
    val snapshot = parser.document().snapshot
    val (sail, seam, mast, loose) = snapshot.shapes
    val selection = snapshot.selectionFor(seam)
    assertEquals("mainsail", selection.element.groupName)
    assertEquals(listOf(sail, seam), selection.shapes)
    assertEquals(selection, snapshot.selectionFor(sail))
    assertTrue(sail in selection)
    assertTrue(seam in selection)
    assertFalse(mast in selection)
    assertFalse(loose in selection)
    assertEquals(listOf(loose), snapshot.selectionFor(loose).shapes)
  }

  @Test
  fun nestedNamedGroupSelectsNearestPartAndOuterPartIncludesDescendants() {
    val parser = StreamingSvg()
    parser.append("<svg><g id='house'><rect/><g id='window'><rect/><line/></g></g><g><circle/><ellipse/></g></svg>")
    val snapshot = parser.document().snapshot
    val (house, window, line, unnamed) = snapshot.shapes
    assertEquals("window", snapshot.selectionFor(line).element.groupName)
    assertEquals(listOf(window, line), snapshot.selectionFor(line).shapes)
    assertEquals(listOf(house, window, line), snapshot.selectionFor(house).shapes)
    assertEquals(listOf(unnamed), snapshot.selectionFor(unnamed).shapes)
    assertEquals(listOf("house", "window"), snapshot.newGroupLabels(0).map { it.first.groupName })
  }

  @Test
  fun recolorEditsEveryShapeInSelectedGroupAndPreservesOtherParts() {
    val svg = """<svg><g id="hull" fill="green"><rect width="10" style="fill:red"/><path d="M0 0H10Z"/><line stroke="blue"/></g><g id="mast"><rect fill="black"/></g></svg>"""
    val parser = StreamingSvg()
    parser.append(svg)
    val document = parser.document()
    val (rect, path, line, mast) = document.snapshot.shapes
    val selection = document.snapshot.selectionFor(path)
    val edits = mutableMapOf(rect.element.start to ShapeEdit(dx = 3f))
    selection.recolor(edits, "#112233") { if (it == line) "stroke" else "fill" }
    assertEquals(setOf(rect, path, line).map { it.element.start }.toSet(), edits.keys)
    assertEquals(3f, edits.getValue(rect.element.start).dx)
    selection.recolor(edits, "#445566") { error("Existing paint choice should be retained") }

    val edited = StreamingSvg()
    edited.append(document.edited(edits))
    val shapes = edited.document().snapshot.shapes
    assertEquals("#445566", shapes[0].element.property("fill"))
    assertEquals("#445566", shapes[1].element.property("fill"))
    assertEquals("#445566", shapes[2].element.property("stroke"))
    assertEquals(mast.element.attributes, shapes[3].element.attributes)
    assertEquals(svg, document.edited(emptyMap()))
  }

  @Test
  fun movingAGroupEditsItsTransformOnceAndKeepsChildTransforms() {
    val svg = """<svg><g id="hull" style="transform:rotate(10)"><g transform="scale(2)"><path d="M0 0H10Z"/></g><rect transform="translate(5 6)"/></g><g id="mast"><rect/></g></svg>"""
    val parser = StreamingSvg()
    parser.append(svg)
    val document = parser.document()
    val selection = document.snapshot.selectionFor(document.snapshot.shapes[1])
    val edits = mutableMapOf<Int, ShapeEdit>()
    selection.move(edits, 2f, -3f)
    selection.move(edits, 4f, 1f)
    assertEquals(mapOf(selection.element.start to ShapeEdit(dx = 6f, dy = -2f)), edits)

    val edited = StreamingSvg()
    edited.append(document.edited(edits))
    val snapshot = edited.document().snapshot
    val (path, rect, mast) = snapshot.shapes
    assertEquals("translate(6.0 -2.0) rotate(10)", snapshot.selectionFor(path).element.property("transform"))
    assertEquals("scale(2)", path.parents.last().property("transform"))
    assertEquals("translate(5 6)", rect.element.property("transform"))
    assertEquals(null, snapshot.selectionFor(mast).element.property("transform"))
  }

  @Test
  fun incompleteAndMismatchedRepliesAreErrors() {
    val parser = StreamingSvg()
    parser.append("<svg><rect width='10'/>")
    assertThrows(IllegalStateException::class.java) { parser.document() }
    assertThrows(IllegalStateException::class.java) { parser.append("</g>") }
  }

  @Test
  fun aClosedRootWithInvalidXmlIsRejected() {
    val parser = StreamingSvg()
    parser.append("<svg><rect width='10' id='a&b'/></svg>")
    assertThrows(IllegalStateException::class.java) { parser.document() }
  }

  @Test
  fun editsPreserveOtherShapesAndResetToExactOriginal() {
    val svg = """<svg viewBox="0 0 10 10"><g transform="scale(2)"><rect width="2" height="2" style="fill:red" transform="rotate(10)"/><circle r="4"/></g></svg>"""
    val parser = StreamingSvg()
    parser.append("text $svg")
    val document = parser.document()
    val shape = document.snapshot.shapes.first()
    val edited = document.edited(mapOf(shape.element.start to ShapeEdit("fill", "#112233", 3f, -2f)))
    assertTrue(edited.contains("style=\"fill:red;fill:#112233\""))
    assertTrue(edited.contains("transform=\"translate(3.0 -2.0) rotate(10)\""))
    assertTrue(edited.contains("<circle r=\"4\"/>"))
    assertEquals(svg, document.edited(emptyMap()))
    val reparsed = StreamingSvg()
    reparsed.append(edited)
    assertTrue(reparsed.complete)
    assertEquals("#112233", reparsed.snapshot.shapes.first().element.property("fill"))
  }
}
