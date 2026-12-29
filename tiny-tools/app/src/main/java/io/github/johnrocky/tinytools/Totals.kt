package io.github.johnrocky.tinytools

import java.math.BigDecimal
import java.math.RoundingMode

internal val Tool.Total.money get() = unit.singleOrNull()?.category == CharCategory.CURRENCY_SYMBOL

internal fun Tool.Total.perTap(line: Amount): BigDecimal {
    val amount = requireNotNull(line.amount).toBigDecimal()
    return if (money) amount.setScale(2, RoundingMode.HALF_UP) else amount
}

private fun Tool.Total.format(number: BigDecimal, button: Boolean): String {
    val sign = if (number.signum() < 0) "−" else if (button) "+" else ""
    val value = number.abs().stripTrailingZeros()
    val digits = if (money && value.scale() > 0) value.setScale(2) else value
    return sign + (if (money) unit else "") + digits.toPlainString()
}

internal fun Tool.Total.button(line: Amount) = format(perTap(line), true)

internal fun Tool.Total.sum(counts: Map<String, Long>): String = format(lines.sumOf {
    perTap(it) * (counts[it.name] ?: 0L).toBigDecimal()
}, false)

/** Only the taps since opening this tool can be undone. */
internal class Taps {
    private val names = ArrayDeque<String>()
    private var lines = emptyList<Amount>()
    val canUndo get() = names.isNotEmpty()

    fun add(saved: Saved, name: String): Saved {
        lines = (saved.tool as Tool.Total).lines
        names.addLast(name)
        return saved.copy(counts = saved.counts + (name to (saved.counts.getOrDefault(name, 0L) + 1)))
    }

    fun undo(saved: Saved): Saved {
        val name = names.removeLastOrNull() ?: return saved
        val count = (saved.counts[name] ?: return saved) - 1
        return saved.copy(counts = if (count == 0L) saved.counts - name else saved.counts + (name to count))
    }

    fun startAgain(saved: Saved): Saved {
        names.clear()
        return saved.copy(counts = emptyMap())
    }

    fun changed(total: Tool.Total) {
        val next = renamed(lines, total.lines, Amount::name, Amount::amount)
        val kept = names.mapNotNull { next[it] }
        lines = total.lines
        names.clear()
        names.addAll(kept)
    }
}
