package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import java.io.StringReader
import javax.xml.parsers.SAXParserFactory
import org.xml.sax.InputSource
import org.xml.sax.SAXException
import org.xml.sax.SAXParseException
import org.xml.sax.helpers.DefaultHandler

internal data class SvgElement(
  val name: String,
  val attributes: Map<String, String>,
  val start: Int,
  val end: Int,
  val selfClosing: Boolean,
) {
  fun property(name: String): String? =
    attributes["style"]?.split(';')?.lastOrNull { it.substringBefore(':').trim() == name }
      ?.substringAfter(':')?.trim() ?: attributes[name]
}

internal val SvgElement.groupName: String?
  get() = attributes["id"]?.takeIf { name == "g" && it.isNotBlank() }
internal val SvgElement.groupLabel: String?
  get() = groupName?.replace('-', ' ')

internal data class SvgShape(val element: SvgElement, val parents: List<SvgElement>)

internal data class SvgSnapshot(val root: SvgElement?, val shapes: List<SvgShape>) {
  fun selectionFor(shape: SvgShape): SvgSelection {
    val group = shape.parents.lastOrNull { it.groupName != null }
    return if (group == null) SvgSelection(shape.element, listOf(shape))
    else SvgSelection(group, shapes.filter { group in it.parents })
  }

  // Snapshots grow in document order. Report each named group's first complete shape once.
  fun newGroupLabels(previousShapeCount: Int): List<Pair<SvgElement, SvgShape>> = buildList {
    val seen = mutableSetOf<Int>()
    for ((index, shape) in shapes.withIndex()) {
      for (group in shape.parents) {
        val name = group.groupName ?: continue
        if (seen.add(group.start) && index >= previousShapeCount && name != "background") {
          add(group to shape)
        }
      }
    }
  }
}

internal data class ShapeEdit(val paint: String? = null, val color: String? = null, val dx: Float = 0f, val dy: Float = 0f)

internal data class SvgSelection(val element: SvgElement, val shapes: List<SvgShape>) {
  private val shapeStarts = shapes.map { it.element.start }.toSet()

  operator fun contains(shape: SvgShape): Boolean = shape.element.start in shapeStarts

  fun recolor(edits: MutableMap<Int, ShapeEdit>, color: String, paintFor: (SvgShape) -> String) {
    for (shape in shapes) {
      val id = shape.element.start
      val old = edits[id] ?: ShapeEdit()
      edits[id] = old.copy(paint = old.paint ?: paintFor(shape), color = color)
    }
  }

  fun move(edits: MutableMap<Int, ShapeEdit>, dx: Float, dy: Float) {
    val old = edits[element.start] ?: ShapeEdit()
    edits[element.start] = old.copy(dx = old.dx + dx, dy = old.dy + dy)
  }
}

internal class SvgDocument(val text: String, val snapshot: SvgSnapshot, private val start: Int) {
  fun edited(edits: Map<Int, ShapeEdit>): String {
    val svg = StringBuilder(text)
    // Replace start tags from the end, keeping all other model text intact.
    val nodes = snapshot.shapes.flatMap { it.parents + it.element }
      .distinctBy { it.start }.sortedByDescending { it.start }
    for (node in nodes) {
      val edit = edits[node.start] ?: continue
      val attrs = node.attributes.toMutableMap()
      if (edit.paint != null && edit.color != null) {
        attrs[edit.paint] = edit.color
        if ("style" in attrs) {
          attrs["style"] = attrs.getValue("style").trimEnd(';') + ";${edit.paint}:${edit.color}"
        }
      }
      if (edit.dx != 0f || edit.dy != 0f) {
        val transform = ("translate(${edit.dx} ${edit.dy}) " + node.property("transform").orEmpty()).trim()
        attrs["transform"] = transform
        // An inline transform takes precedence over the presentation attribute.
        if (node.attributes["style"]?.split(';')?.any { it.substringBefore(':').trim() == "transform" } == true) {
          attrs["style"] = attrs.getValue("style").trimEnd(';') + ";transform:$transform"
        }
      }
      val tag = buildString {
        append('<').append(node.name)
        for ((key, value) in attrs) {
          append(' ').append(key).append("=\"").append(escape(value)).append('"')
        }
        append(if (node.selfClosing) "/>" else ">")
      }
      svg.replace(node.start - start, node.end - start, tag)
    }
    return svg.toString()
  }

  private fun escape(value: String) = value.replace("&", "&amp;").replace("\"", "&quot;")
    .replace("<", "&lt;").replace(">", "&gt;")
}

/** Reads whole XML tags from arbitrary chunks, maintaining the open-element stack. */
internal class StreamingSvg {
  private val raw = StringBuilder()
  private var cursor = 0
  private var tagStart = -1
  private var quote: Char? = null
  private val stack = mutableListOf<SvgElement>()
  private val shapes = mutableListOf<SvgShape>()
  private var root: SvgElement? = null
  private var end = -1

  val snapshot: SvgSnapshot get() = SvgSnapshot(root, shapes.toList())
  val shapeCount: Int get() = shapes.size
  val complete: Boolean get() = end >= 0

  fun append(chunk: String): Boolean {
    if (complete) return false
    val previousRoot = root
    val previousCount = shapes.size
    raw.append(chunk)
    while (cursor < raw.length && !complete) {
      if (tagStart < 0) {
        if (raw[cursor] == '<') {
          tagStart = cursor
        } else if (root != null && !raw[cursor].isWhitespace() &&
          stack.lastOrNull()?.name in setOf("svg", "g")
        ) {
          error("Unexpected text in SVG.")
        }
        cursor++
        continue
      }
      // Comments, CDATA and processing instructions can contain angle brackets.
      val remaining = raw.length - tagStart
      val special = SPECIAL.firstOrNull { (prefix, _) ->
        raw.substring(tagStart, tagStart + minOf(remaining, prefix.length)) ==
          prefix.take(minOf(remaining, prefix.length))
      }
      if (special != null) {
        val (prefix, suffix) = special
        if (remaining < prefix.length) break
        val close = raw.indexOf(suffix, tagStart + prefix.length)
        if (close < 0) break
        cursor = close + suffix.length
        tagStart = -1
        continue
      }
      val ch = raw[cursor++]
      if (quote != null) {
        if (ch == quote) quote = null
      } else if (ch == '\'' || ch == '"') {
        quote = ch
      } else if (ch == '>') {
        consumeTag(raw.substring(tagStart, cursor), tagStart, cursor)
        tagStart = -1
      } else if (ch == '<' && root == null) {
        // Ignore prose or Markdown before the actual SVG.
        tagStart = cursor - 1
      }
    }
    return root != previousRoot || shapes.size != previousCount
  }

  fun document(): SvgDocument {
    check(complete) { "The model reply ended without a complete SVG." }
    val start = checkNotNull(root).start
    val text = raw.substring(start, end)
    // Verify the final XML as well as the streaming stack. The root slice never includes
    // a document type, and the entity resolver rejects any external resource.
    try {
      val reader = SAXParserFactory.newInstance().newSAXParser().xmlReader
      reader.entityResolver = org.xml.sax.EntityResolver { _, _ ->
        throw SAXException("External entities are unsupported.")
      }
      reader.errorHandler = object : DefaultHandler() {
        override fun error(e: SAXParseException) { throw e }
        override fun fatalError(e: SAXParseException) { throw e }
      }
      reader.parse(InputSource(StringReader(text)))
    } catch (failure: Exception) {
      throw IllegalStateException("The model did not return valid SVG XML.", failure)
    }
    return SvgDocument(text, snapshot, start)
  }

  private fun consumeTag(tag: String, start: Int, finish: Int) {
    if (root == null && !ROOT_START.containsMatchIn(tag)) return
    if (tag.startsWith("</")) {
      val name = tag.substring(2, tag.length - 1).trim()
      val node = stack.lastOrNull()
      check(node != null && node.name == name) { "The model returned mismatched SVG tags." }
      stack.removeAt(stack.lastIndex)
      addShape(node)
      if (stack.isEmpty()) end = finish
      return
    }
    val selfClosing = tag.endsWith("/>")
    val body = tag.substring(1, tag.length - if (selfClosing) 2 else 1)
    val nameMatch = NAME.find(body)
    check(nameMatch != null && nameMatch.range.first == 0) { "Invalid SVG tag." }
    val name = nameMatch.value
    val attrs = linkedMapOf<String, String>()
    var pos = nameMatch.range.last + 1
    while (pos < body.length) {
      if (body.substring(pos).isBlank()) break
      val attr = ATTRIBUTE.find(body, pos)
      check(attr != null && attr.range.first == pos) { "Invalid SVG attribute in <$name>." }
      val key = attr.groupValues[1]
      check(key !in attrs) { "Duplicate SVG attribute: $key." }
      attrs[key] = decode(attr.groups[2]?.value ?: attr.groupValues[3])
      pos = attr.range.last + 1
    }
    val node = SvgElement(name, attrs, start, finish, selfClosing)
    if (root == null) root = node
    if (selfClosing) {
      addShape(node)
      if (stack.isEmpty()) end = finish
    } else {
      stack.add(node)
    }
  }

  private fun addShape(node: SvgElement) {
    if (node.name in SHAPES && stack.all { it.name == "svg" || it.name == "g" }) {
      shapes.add(SvgShape(node, stack.toList()))
    }
  }

  private fun decode(value: String): String = ENTITY.replace(value) { match ->
    when (val token = match.groupValues[1]) {
      "amp" -> "&"
      "lt" -> "<"
      "gt" -> ">"
      "quot" -> "\""
      "apos" -> "'"
      else -> {
        val code = if (token.startsWith("#x")) token.substring(2).toIntOrNull(16)
        else if (token.startsWith("#")) token.substring(1).toIntOrNull() else null
        check(code != null && Character.isValidCodePoint(code)) { "Invalid SVG entity." }
        String(Character.toChars(code))
      }
    }
  }

  private companion object {
    val SHAPES = setOf("path", "rect", "circle", "ellipse", "line", "polyline", "polygon")
    val ROOT_START = Regex("^<svg(?=[\\s/>])")
    val NAME = Regex("[A-Za-z_][A-Za-z0-9_.:-]*")
    val ATTRIBUTE = Regex("""\s+([A-Za-z_][A-Za-z0-9_.:-]*)\s*=\s*(?:"([^"<]*)"|'([^'<]*)')""")
    val ENTITY = Regex("&([^;]+);")
    val SPECIAL = listOf("<!--" to "-->", "<![CDATA[" to "]]>", "<?" to "?>")
  }
}
