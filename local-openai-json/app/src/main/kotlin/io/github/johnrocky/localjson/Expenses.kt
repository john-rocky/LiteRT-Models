package io.github.johnrocky.localjson

import kotlinx.serialization.Serializable
import java.math.BigDecimal

@Serializable
data class Expense(
    val merchant: String,
    val date: String,
    val total: Double,
    val currency: String,
    val category: String,
)

val expenseSchema = """
    {
      "type": "object",
      "properties": {
        "merchant": {"type": "string"},
        "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
        "total": {"type": "number"},
        "currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "GBP"]},
        "category": {"type": "string", "enum": ["meals", "travel", "lodging", "office", "other"]}
      },
      "required": ["merchant", "date", "total", "currency", "category"],
      "additionalProperties": false
    }
""".trimIndent()

val extractionInstruction = """
    Extract the expense from the last note as JSON with the fields merchant, date (YYYY-MM-DD), total (a number), currency and category (meals, travel, lodging, office or other).
    Copy the merchant's name and the total amount exactly as written in the note; do not add or compute anything. No markdown.
    Write compact JSON with no spaces outside strings, like {"merchant":"Juniper Spoon","date":"2026-01-31","total":12.5,"currency":"USD","category":"meals"}.
""".trimIndent()

data class Sample(val label: String, val note: String, val expected: Expense)

val samples = listOf(
    Sample(
        "Lunch",
        "Lunch with two clients at Blue Fern Cafe on Dec 3 2026, two lattes and a club sandwich, 18.40 USD with tax.",
        Expense("Blue Fern Cafe", "2026-12-03", 18.40, "USD", "meals"),
    ),
    Sample(
        "Train",
        "On 14 March 2026 I paid North Rail 64.50 EUR for a train ticket. Category: travel.",
        Expense("North Rail", "2026-03-14", 64.50, "EUR", "travel"),
    ),
    Sample(
        "Hotel",
        "One night of lodging at Maple Hotel on July 9, 2026 cost 14800 JPY including tax.",
        Expense("Maple Hotel", "2026-07-09", 14800.0, "JPY", "lodging"),
    ),
    Sample(
        "Office",
        "Office supplies from Paper Lane on 22 April 2025. Printer paper and pens, total 27.95 GBP. Category: office.",
        Expense("Paper Lane", "2025-04-22", 27.95, "GBP", "office"),
    ),
    Sample(
        "Other",
        "Paid 12.00 USD to Green Leaf on January 5, 2026 for a houseplant. File under other.",
        Expense("Green Leaf", "2026-01-05", 12.00, "USD", "other"),
    ),
)

data class Field(val label: String, val value: String, val expected: String?, val correct: Boolean?)

fun Expense.fields(answer: Expense?): List<Field> {
    fun field(name: String, actual: String, expected: String?) =
        Field(name, actual, expected, expected?.let { actual.trim().equals(it.trim(), ignoreCase = true) })
    val difference = answer?.let { BigDecimal.valueOf(total).subtract(BigDecimal.valueOf(it.total)).abs() }
    return listOf(
        field("Merchant", merchant, answer?.merchant),
        field("Date", date, answer?.date),
        Field("Total", total.toString(), answer?.total?.toString(), difference?.let { it <= BigDecimal("0.005") }),
        field("Currency", currency, answer?.currency),
        field("Category", category, answer?.category),
    )
}

data class Extraction(val raw: String, val parsed: Result<Expense>, val backend: String)
