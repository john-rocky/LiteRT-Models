package io.github.johnrocky.tinytools

import java.text.DecimalFormatSymbols

private val groups = Regex("[-+]?[1-9]\\d{0,2}(,\\d{3})+(\\.\\d*)?")
private val ofMoney = Regex("(each|per|apiece|to pay|in total|total|left|off|saved)( .*)?|amount|tip|cost|price|change|bill|value|[$€£]?", RegexOption.IGNORE_CASE)

/** Does a comma begin the decimals in the region the phone is set to? */
internal fun commaDecimals() = DecimalFormatSymbols.getInstance().decimalSeparator == ','

/** What a person typed into a number field: "1,000" is a thousand where a point begins the decimals, "1,5" is one and a half. */
internal fun typedNumber(text: String, commaDecimals: Boolean = commaDecimals()): Double? {
    val plain = buildString {
        for (c in text.trim()) append(if (c.isDigit()) c.digitToInt().digitToChar() else c)
    }
    val number = if (!commaDecimals && groups.matches(plain)) plain.replace(",", "") else plain.replace(',', '.')
    return number.toDoubleOrNull()?.takeIf { it.isFinite() }
}

/** The money a sentence speaks of, or null. */
internal fun moneySign(words: String): String? = words.firstOrNull { it in "$€£" }?.toString()

/** The sign belongs in front of a result only when the model names no other measure for it, such as percent or euros. */
internal fun signOfResult(sign: String?, unit: String?) = sign?.takeIf { ofMoney.matches(unit.orEmpty().trim()) }
