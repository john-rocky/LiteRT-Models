package com.johnrocky.askphoto

import java.util.Locale

internal fun timingLine(firstMs: Long, totalMs: Long): String = String.format(
    Locale.ROOT,
    "First word in %.1f s · answered in %.1f s · on this phone (CPU)",
    firstMs / 1000.0,
    totalMs / 1000.0,
)
