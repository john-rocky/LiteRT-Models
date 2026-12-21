package io.github.johnrocky.hfmodels.samples.unlimitedsvg

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Region
import android.graphics.Typeface
import android.os.SystemClock
import android.text.TextPaint
import android.text.TextUtils
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import androidx.core.graphics.PathParser
import kotlin.math.min
import kotlin.math.tan

internal class SvgCanvas(context: Context) : View(context) {
  private var snapshot = SvgSnapshot(null, emptyList())
  private val geometry = mutableMapOf<Int, Path>()
  private val changes = linkedMapOf<Int, ShapeEdit>()
  private var selected: SvgSelection? = null
  private val partLabels = mutableListOf<PartLabel>()
  private var entries = emptyList<Entry>()
  private var editing = false
  private var lastX = 0f
  private var lastY = 0f
  private var dragging = false
  private val density = resources.displayMetrics.density
  private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
  private val screenPath = Path()
  private val viewportBounds = RectF()
  private val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.rgb(0, 105, 205)
    style = Paint.Style.STROKE
    strokeWidth = 2 * density
  }
  private val labelText = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.WHITE
    typeface = Typeface.DEFAULT_BOLD
    textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 20f, resources.displayMetrics)
  }
  private val labelBackground = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.rgb(26, 36, 45)
  }
  var onSelectionChanged: (Boolean) -> Unit = {}

  private data class PartLabel(val name: String, val shapeStart: Int, var expiresAt: Long? = null)

  private data class Entry(
    val shape: SvgShape,
    val path: Path,
    val matrix: Matrix,
    val fill: Int?,
    val stroke: Int?,
    val strokeWidth: Float,
    val opacity: Float,
    val fillOpacity: Float,
    val strokeOpacity: Float,
    val lineCap: Paint.Cap,
    val lineJoin: Paint.Join,
  )

  fun show(next: SvgSnapshot) {
    val previous = snapshot
    if (next.root != previous.root) geometry.clear()
    // Validate complete paths before publishing the snapshot, even before layout.
    for (shape in next.shapes) geometry.getOrPut(shape.element.start) { path(shape.element) }
    snapshot = next
    try {
      rebuild()
    } catch (failure: Throwable) {
      snapshot = previous
      rebuild()
      throw failure
    }
    if (!editing) {
      val previousCount = if (next.root == previous.root) previous.shapes.size else 0
      for ((group, shape) in next.newGroupLabels(previousCount)) {
        partLabels.add(PartLabel(checkNotNull(group.groupLabel), shape.element.start))
      }
    }
  }

  fun clear() {
    editing = false
    geometry.clear()
    changes.clear()
    select(null)
    show(SvgSnapshot(null, emptyList()))
  }

  fun enableEditing(enabled: Boolean) {
    editing = enabled
    if (!enabled) select(null)
  }

  fun resetEdits() {
    changes.clear()
    select(null)
    rebuild()
  }

  fun editedSvg(document: SvgDocument): String = document.edited(changes)

  fun recolor(color: String) {
    val selection = selected ?: return
    val byStart = entries.associateBy { it.shape.element.start }
    selection.recolor(changes, color) { shape ->
      val entry = byStart.getValue(shape.element.start)
      if (shape.element.name == "line" || (entry.fill == null && entry.stroke != null)) "stroke" else "fill"
    }
    rebuild()
  }

  override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
    rebuild()
  }

  private fun rebuild() {
    val root = snapshot.root
    if (root == null || width <= 0 || height <= 0) {
      entries = emptyList()
      invalidate()
      return
    }
    val viewport = viewport(root)
    entries = snapshot.shapes.map { shape ->
      val node = shape.element
      val edit = changes[node.start]
      val matrix = Matrix(viewport)
      for (ancestor in shape.parents) applyTransform(matrix, ancestor)
      applyTransform(matrix, node)
      fun inherited(name: String, default: String): String =
        (listOf(node) + shape.parents.asReversed()).firstNotNullOfOrNull {
          it.property(name)?.takeUnless { value -> value == "inherit" }
        } ?: default
      fun paintColor(name: String, default: String): Int? {
        val value = if (edit?.paint == name) checkNotNull(edit.color) else inherited(name, default)
        return color(if (value == "currentColor") inherited("color", "black") else value)
      }
      val path = geometry.getOrPut(node.start) { path(node) }
      path.fillType = if (inherited("fill-rule", "nonzero") == "evenodd")
        Path.FillType.EVEN_ODD else Path.FillType.WINDING
      Entry(
        shape, path, matrix,
        paintColor("fill", "black"),
        paintColor("stroke", "none"),
        length(inherited("stroke-width", "1"), 1f).coerceAtLeast(0f),
        opacity(node.property("opacity")),
        opacity(inherited("fill-opacity", "1")),
        opacity(inherited("stroke-opacity", "1")),
        when (inherited("stroke-linecap", "butt")) {
          "round" -> Paint.Cap.ROUND
          "square" -> Paint.Cap.SQUARE
          else -> Paint.Cap.BUTT
        },
        when (inherited("stroke-linejoin", "miter")) {
          "round" -> Paint.Join.ROUND
          "bevel" -> Paint.Join.BEVEL
          else -> Paint.Join.MITER
        },
      )
    }
    invalidate()
  }

  private fun applyTransform(matrix: Matrix, node: SvgElement) {
    changes[node.start]?.let { matrix.preTranslate(it.dx, it.dy) }
    matrix.preConcat(transform(node.property("transform")))
  }

  private fun viewport(root: SvgElement): Matrix {
    val box = numbers(root.attributes["viewBox"])
    val hasBox = box.size == 4 && box[2] > 0f && box[3] > 0f
    val bw = if (hasBox) box[2] else length(root.attributes["width"], 300f).takeIf { it > 0f } ?: 300f
    val bh = if (hasBox) box[3] else length(root.attributes["height"], 150f).takeIf { it > 0f } ?: 150f
    val vw = length(root.attributes["width"], bw).takeIf { it > 0f } ?: bw
    val vh = length(root.attributes["height"], bh).takeIf { it > 0f } ?: bh
    val outerScale = min(width / vw, height / vh)
    val left = (width - vw * outerScale) / 2
    val top = (height - vh * outerScale) / 2
    viewportBounds.set(left, top, left + vw * outerScale, top + vh * outerScale)
    val matrix = Matrix()
    matrix.setTranslate(left, top)
    matrix.preScale(outerScale, outerScale)
    if (hasBox) {
      val aspect = root.attributes["preserveAspectRatio"] ?: "xMidYMid meet"
      var sx = vw / bw
      var sy = vh / bh
      if (!aspect.startsWith("none")) {
        val uniform = if ("slice" in aspect) maxOf(sx, sy) else min(sx, sy)
        sx = uniform
        sy = uniform
        val ax = when {
          "xMin" in aspect -> 0f
          "xMax" in aspect -> 1f
          else -> .5f
        }
        val ay = when {
          "YMin" in aspect -> 0f
          "YMax" in aspect -> 1f
          else -> .5f
        }
        matrix.preTranslate((vw - bw * sx) * ax, (vh - bh * sy) * ay)
      }
      matrix.preScale(sx, sy)
      matrix.preTranslate(-box[0], -box[1])
    }
    return matrix
  }

  override fun onDraw(canvas: Canvas) {
    super.onDraw(canvas)
    canvas.drawColor(Color.WHITE)
    val viewportSave = canvas.save()
    canvas.clipRect(viewportBounds)
    // Keep common ancestor layers open across sibling shapes for group opacity.
    val open = mutableListOf<SvgElement>()
    val layers = mutableListOf<Int>()
    for (entry in entries) {
      val parents = entry.shape.parents
      var common = 0
      while (common < open.size && common < parents.size && open[common] == parents[common]) common++
      while (open.size > common) {
        canvas.restoreToCount(layers.removeAt(layers.lastIndex))
        open.removeAt(open.lastIndex)
      }
      for (i in common until parents.size) {
        val parent = parents[i]
        val alpha = opacity(parent.property("opacity"))
        layers.add(if (alpha < 1f) canvas.saveLayerAlpha(null, (alpha * 255).toInt()) else canvas.save())
        open.add(parent)
      }
      drawEntry(canvas, entry)
    }
    while (layers.isNotEmpty()) canvas.restoreToCount(layers.removeAt(layers.lastIndex))
    selected?.let { selection ->
      for (entry in entries) {
        if (entry.shape !in selection) continue
        screenPath.reset()
        entry.path.transform(entry.matrix, screenPath)
        canvas.drawPath(screenPath, outline)
      }
    }
    canvas.restoreToCount(viewportSave)
    drawLabels(canvas)
  }

  private fun drawLabels(canvas: Canvas) {
    val occupied = mutableListOf<RectF>()
    selected?.element?.groupLabel?.let { name ->
      drawLabel(canvas, name, width / 2f, 4 * density, occupied)
      return
    }
    val now = SystemClock.uptimeMillis()
    partLabels.removeAll { it.expiresAt?.let { end -> end <= now } == true }
    for (label in partLabels) {
      val entry = entries.firstOrNull { it.shape.element.start == label.shapeStart } ?: continue
      val bounds = RectF()
      screenPath.reset()
      entry.path.transform(entry.matrix, screenPath)
      screenPath.computeBounds(bounds, true)
      val labelHeight = labelText.fontMetrics.run { descent - ascent } + 12 * density
      val above = bounds.top - labelHeight - 4 * density
      val top = if (above >= 0f) above else bounds.bottom + 4 * density
      drawLabel(canvas, label.name, bounds.centerX(), top, occupied)
      if (label.expiresAt == null) label.expiresAt = now + 1000
    }
    partLabels.mapNotNull { it.expiresAt }.minOrNull()?.let { postInvalidateDelayed(it - now) }
  }

  private fun drawLabel(canvas: Canvas, name: String, centerX: Float, top: Float, occupied: MutableList<RectF>) {
    val margin = 4 * density
    val padX = 10 * density
    val padY = 6 * density
    val available = width - 2 * (margin + padX)
    if (available <= 0f) return
    val text = TextUtils.ellipsize(name, labelText, available, TextUtils.TruncateAt.END).toString()
    val labelWidth = labelText.measureText(text) + 2 * padX
    val metrics = labelText.fontMetrics
    val labelHeight = metrics.descent - metrics.ascent + 2 * padY
    val left = (centerX - labelWidth / 2).coerceIn(margin, maxOf(margin, width - margin - labelWidth))
    val maxTop = maxOf(margin, height - margin - labelHeight)
    val preferred = top.coerceIn(margin, maxTop)
    // Try nearby free positions when multiple groups finish in one streaming update.
    val candidates = (listOf(preferred) + occupied.flatMap { listOf(it.top - margin - labelHeight, it.bottom + margin) })
      .filter { it in margin..maxTop }.sortedBy { kotlin.math.abs(it - preferred) }
    val y = candidates.firstOrNull { candidate ->
      val rect = RectF(left, candidate, left + labelWidth, candidate + labelHeight)
      occupied.none { RectF.intersects(it, rect) }
    } ?: preferred
    val bounds = RectF(left, y, left + labelWidth, y + labelHeight)
    occupied.add(bounds)
    canvas.drawRoundRect(bounds, 6 * density, 6 * density, labelBackground)
    canvas.drawText(text, left + padX, y + padY - metrics.ascent, labelText)
  }

  private fun configureStroke(entry: Entry) {
    paint.style = Paint.Style.STROKE
    paint.strokeWidth = entry.strokeWidth
    paint.strokeCap = entry.lineCap
    paint.strokeJoin = entry.lineJoin
  }

  private fun drawEntry(canvas: Canvas, entry: Entry) {
    val saved = if (entry.opacity < 1f) canvas.saveLayerAlpha(null, (entry.opacity * 255).toInt()) else canvas.save()
    canvas.concat(entry.matrix)
    entry.fill?.let {
      paint.style = Paint.Style.FILL
      paint.color = it
      paint.alpha = (Color.alpha(it) * entry.fillOpacity).toInt()
      canvas.drawPath(entry.path, paint)
    }
    entry.stroke?.takeIf { entry.strokeWidth > 0f }?.let {
      configureStroke(entry)
      paint.color = it
      paint.alpha = (Color.alpha(it) * entry.strokeOpacity).toInt()
      canvas.drawPath(entry.path, paint)
    }
    canvas.restoreToCount(saved)
  }

  private fun contains(entry: Entry, x: Float, y: Float): Boolean {
    if (!viewportBounds.contains(x, y)) return false
    if (entry.opacity == 0f || entry.shape.parents.any { opacity(it.property("opacity")) == 0f }) return false
    val screen = Path()
    entry.path.transform(entry.matrix, screen)
    val clip = Region(0, 0, width, height)
    fun hit(path: Path) = Region().apply { setPath(path, clip) }.contains(x.toInt(), y.toInt())
    if (entry.fill != null && entry.fillOpacity > 0f && Color.alpha(entry.fill) > 0 && hit(screen)) return true
    if (entry.stroke != null && entry.strokeOpacity > 0f && Color.alpha(entry.stroke) > 0 && entry.strokeWidth > 0f) {
      configureStroke(entry)
      val stroke = Path()
      paint.getFillPath(entry.path, stroke)
      stroke.transform(entry.matrix)
      if (hit(stroke)) return true
      paint.strokeWidth = 12 * density
      paint.strokeCap = Paint.Cap.ROUND
      paint.strokeJoin = Paint.Join.ROUND
      val target = Path()
      paint.getFillPath(screen, target)
      return hit(target)
    }
    return false
  }

  private fun select(shape: SvgShape?) {
    partLabels.clear()
    selected = shape?.let { snapshot.selectionFor(it) }
    onSelectionChanged(selected != null)
    invalidate()
  }

  @SuppressLint("ClickableViewAccessibility")
  override fun onTouchEvent(event: MotionEvent): Boolean {
    if (!editing) return false
    when (event.actionMasked) {
      MotionEvent.ACTION_DOWN -> {
        val target = entries.asReversed().firstOrNull { contains(it, event.x, event.y) }
        select(target?.shape)
        dragging = target != null
        lastX = event.x
        lastY = event.y
        if (dragging) parent.requestDisallowInterceptTouchEvent(true)
        return true
      }
      MotionEvent.ACTION_MOVE -> {
        val selection = selected
        val root = snapshot.root
        if (dragging && selection != null && root != null) {
          val parentMatrix = viewport(root)
          for (ancestor in selection.shapes.first().parents) {
            if (ancestor == selection.element) break
            applyTransform(parentMatrix, ancestor)
          }
          val inverse = Matrix()
          if (parentMatrix.invert(inverse)) {
            val delta = floatArrayOf(event.x - lastX, event.y - lastY)
            inverse.mapVectors(delta)
            selection.move(changes, delta[0], delta[1])
            rebuild()
          }
        }
        lastX = event.x
        lastY = event.y
        return true
      }
      MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
        dragging = false
        parent.requestDisallowInterceptTouchEvent(false)
        if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
        return true
      }
    }
    return true
  }

  override fun performClick(): Boolean {
    super.performClick()
    return true
  }

  // AndroidX supplies the SVG path command implementation, including curves and elliptical arcs.
  @SuppressLint("RestrictedApi")
  private fun path(node: SvgElement): Path {
    fun n(name: String) = length(node.attributes[name], 0f)
    return Path().apply {
      when (node.name) {
        "path" -> set(PathParser.createPathFromPathData(node.attributes["d"].orEmpty()))
        "rect" -> {
          val r = RectF(n("x"), n("y"), n("x") + n("width"), n("y") + n("height"))
          if (r.width() > 0 && r.height() > 0) {
            val rx = (if ("rx" in node.attributes) n("rx") else n("ry")).coerceIn(0f, r.width() / 2)
            val ry = (if ("ry" in node.attributes) n("ry") else n("rx")).coerceIn(0f, r.height() / 2)
            addRoundRect(r, rx, ry, Path.Direction.CW)
          }
        }
        "circle" -> if (n("r") > 0) addCircle(n("cx"), n("cy"), n("r"), Path.Direction.CW)
        "ellipse" -> if (n("rx") > 0 && n("ry") > 0) {
          addOval(n("cx") - n("rx"), n("cy") - n("ry"), n("cx") + n("rx"), n("cy") + n("ry"), Path.Direction.CW)
        }
        "line" -> {
          moveTo(n("x1"), n("y1"))
          lineTo(n("x2"), n("y2"))
        }
        "polyline", "polygon" -> {
          val points = numbers(node.attributes["points"])
          if (points.size >= 2) {
            moveTo(points[0], points[1])
            for (i in 2 until points.size - 1 step 2) lineTo(points[i], points[i + 1])
            if (node.name == "polygon") close()
          }
        }
      }
    }
  }

  private fun transform(value: String?): Matrix {
    val result = Matrix()
    for (match in TRANSFORM.findAll(value.orEmpty())) {
      val args = numbers(match.groupValues[2])
      val operation = Matrix()
      when (match.groupValues[1]) {
        "matrix" -> if (args.size == 6) {
          val (a, b, c, d, e) = args
          operation.setValues(floatArrayOf(a, c, e, b, d, args[5], 0f, 0f, 1f))
        }
        "translate" -> if (args.isNotEmpty()) operation.setTranslate(args[0], args.getOrElse(1) { 0f })
        "scale" -> if (args.isNotEmpty()) operation.setScale(args[0], args.getOrElse(1) { args[0] })
        "rotate" -> if (args.isNotEmpty()) operation.setRotate(args[0], args.getOrElse(1) { 0f }, args.getOrElse(2) { 0f })
        "skewX" -> if (args.size == 1) operation.setSkew(tan(Math.toRadians(args[0].toDouble())).toFloat(), 0f)
        "skewY" -> if (args.size == 1) operation.setSkew(0f, tan(Math.toRadians(args[0].toDouble())).toFloat())
      }
      result.preConcat(operation)
    }
    return result
  }

  private fun color(value: String): Int? {
    val v = value.trim().lowercase()
    if (v == "none") return null
    if (v == "transparent") return Color.TRANSPARENT
    if (v.startsWith("#")) {
      val hex = v.drop(1)
      val expanded = if (hex.length == 3 || hex.length == 4) hex.map { "$it$it" }.joinToString("") else hex
      val androidHex = if (expanded.length == 8) expanded.takeLast(2) + expanded.take(6) else expanded
      return runCatching { Color.parseColor("#$androidHex") }.getOrNull()
    }
    if (v.startsWith("rgb(") || v.startsWith("rgba(")) {
      val parts = v.substringAfter('(').substringBefore(')').split(Regex("[,\\s/]+")).filter { it.isNotBlank() }
      if (parts.size in 3..4) {
        fun component(s: String): Int {
          val number = s.trimEnd('%').toFloatOrNull() ?: 0f
          return (if (s.endsWith('%')) number * 255 / 100 else number).toInt().coerceIn(0, 255)
        }
        return Color.argb((opacity(parts.getOrNull(3)) * 255).toInt(), component(parts[0]), component(parts[1]), component(parts[2]))
      }
    }
    return NAMED_COLORS[v]?.let { Color.parseColor(it) }
  }

  private fun opacity(value: String?): Float {
    if (value == null) return 1f
    val n = length(value.trimEnd('%'), 1f)
    return (if (value.endsWith('%')) n / 100 else n).coerceIn(0f, 1f)
  }

  private fun length(value: String?, fallback: Float): Float =
    value?.trim()?.removeSuffix("px")?.toFloatOrNull()?.takeIf { it.isFinite() } ?: fallback

  private fun numbers(value: String?): List<Float> = NUMBER.findAll(value.orEmpty()).mapNotNull {
    it.value.toFloatOrNull()?.takeIf(Float::isFinite)
  }.toList()

  private companion object {
    val NUMBER = Regex("""[+-]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][+-]?\d+)?""")
    // Standard CSS named colors used by SVG solid paints.
    val NAMED_COLORS = mapOf(
      "aliceblue" to "#f0f8ff",
      "antiquewhite" to "#faebd7",
      "aqua" to "#00ffff",
      "aquamarine" to "#7fffd4",
      "azure" to "#f0ffff",
      "beige" to "#f5f5dc",
      "bisque" to "#ffe4c4",
      "black" to "#000000",
      "blanchedalmond" to "#ffebcd",
      "blue" to "#0000ff",
      "blueviolet" to "#8a2be2",
      "brown" to "#a52a2a",
      "burlywood" to "#deb887",
      "cadetblue" to "#5f9ea0",
      "chartreuse" to "#7fff00",
      "chocolate" to "#d2691e",
      "coral" to "#ff7f50",
      "cornflowerblue" to "#6495ed",
      "cornsilk" to "#fff8dc",
      "crimson" to "#dc143c",
      "cyan" to "#00ffff",
      "darkblue" to "#00008b",
      "darkcyan" to "#008b8b",
      "darkgoldenrod" to "#b8860b",
      "darkgray" to "#a9a9a9",
      "darkgreen" to "#006400",
      "darkgrey" to "#a9a9a9",
      "darkkhaki" to "#bdb76b",
      "darkmagenta" to "#8b008b",
      "darkolivegreen" to "#556b2f",
      "darkorange" to "#ff8c00",
      "darkorchid" to "#9932cc",
      "darkred" to "#8b0000",
      "darksalmon" to "#e9967a",
      "darkseagreen" to "#8fbc8f",
      "darkslateblue" to "#483d8b",
      "darkslategray" to "#2f4f4f",
      "darkslategrey" to "#2f4f4f",
      "darkturquoise" to "#00ced1",
      "darkviolet" to "#9400d3",
      "deeppink" to "#ff1493",
      "deepskyblue" to "#00bfff",
      "dimgray" to "#696969",
      "dimgrey" to "#696969",
      "dodgerblue" to "#1e90ff",
      "firebrick" to "#b22222",
      "floralwhite" to "#fffaf0",
      "forestgreen" to "#228b22",
      "fuchsia" to "#ff00ff",
      "gainsboro" to "#dcdcdc",
      "ghostwhite" to "#f8f8ff",
      "gold" to "#ffd700",
      "goldenrod" to "#daa520",
      "gray" to "#808080",
      "green" to "#008000",
      "greenyellow" to "#adff2f",
      "grey" to "#808080",
      "honeydew" to "#f0fff0",
      "hotpink" to "#ff69b4",
      "indianred" to "#cd5c5c",
      "indigo" to "#4b0082",
      "ivory" to "#fffff0",
      "khaki" to "#f0e68c",
      "lavender" to "#e6e6fa",
      "lavenderblush" to "#fff0f5",
      "lawngreen" to "#7cfc00",
      "lemonchiffon" to "#fffacd",
      "lightblue" to "#add8e6",
      "lightcoral" to "#f08080",
      "lightcyan" to "#e0ffff",
      "lightgoldenrodyellow" to "#fafad2",
      "lightgray" to "#d3d3d3",
      "lightgreen" to "#90ee90",
      "lightgrey" to "#d3d3d3",
      "lightpink" to "#ffb6c1",
      "lightsalmon" to "#ffa07a",
      "lightseagreen" to "#20b2aa",
      "lightskyblue" to "#87cefa",
      "lightslategray" to "#778899",
      "lightslategrey" to "#778899",
      "lightsteelblue" to "#b0c4de",
      "lightyellow" to "#ffffe0",
      "lime" to "#00ff00",
      "limegreen" to "#32cd32",
      "linen" to "#faf0e6",
      "magenta" to "#ff00ff",
      "maroon" to "#800000",
      "mediumaquamarine" to "#66cdaa",
      "mediumblue" to "#0000cd",
      "mediumorchid" to "#ba55d3",
      "mediumpurple" to "#9370db",
      "mediumseagreen" to "#3cb371",
      "mediumslateblue" to "#7b68ee",
      "mediumspringgreen" to "#00fa9a",
      "mediumturquoise" to "#48d1cc",
      "mediumvioletred" to "#c71585",
      "midnightblue" to "#191970",
      "mintcream" to "#f5fffa",
      "mistyrose" to "#ffe4e1",
      "moccasin" to "#ffe4b5",
      "navajowhite" to "#ffdead",
      "navy" to "#000080",
      "oldlace" to "#fdf5e6",
      "olive" to "#808000",
      "olivedrab" to "#6b8e23",
      "orange" to "#ffa500",
      "orangered" to "#ff4500",
      "orchid" to "#da70d6",
      "palegoldenrod" to "#eee8aa",
      "palegreen" to "#98fb98",
      "paleturquoise" to "#afeeee",
      "palevioletred" to "#db7093",
      "papayawhip" to "#ffefd5",
      "peachpuff" to "#ffdab9",
      "peru" to "#cd853f",
      "pink" to "#ffc0cb",
      "plum" to "#dda0dd",
      "powderblue" to "#b0e0e6",
      "purple" to "#800080",
      "rebeccapurple" to "#663399",
      "red" to "#ff0000",
      "rosybrown" to "#bc8f8f",
      "royalblue" to "#4169e1",
      "saddlebrown" to "#8b4513",
      "salmon" to "#fa8072",
      "sandybrown" to "#f4a460",
      "seagreen" to "#2e8b57",
      "seashell" to "#fff5ee",
      "sienna" to "#a0522d",
      "silver" to "#c0c0c0",
      "skyblue" to "#87ceeb",
      "slateblue" to "#6a5acd",
      "slategray" to "#708090",
      "slategrey" to "#708090",
      "snow" to "#fffafa",
      "springgreen" to "#00ff7f",
      "steelblue" to "#4682b4",
      "tan" to "#d2b48c",
      "teal" to "#008080",
      "thistle" to "#d8bfd8",
      "tomato" to "#ff6347",
      "turquoise" to "#40e0d0",
      "violet" to "#ee82ee",
      "wheat" to "#f5deb3",
      "white" to "#ffffff",
      "whitesmoke" to "#f5f5f5",
      "yellow" to "#ffff00",
      "yellowgreen" to "#9acd32",
    )
    val TRANSFORM = Regex("""([A-Za-z]+)\s*\(([^)]*)\)""")
  }
}
