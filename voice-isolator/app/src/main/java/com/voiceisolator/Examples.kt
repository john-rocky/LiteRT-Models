package com.voiceisolator

internal data class Example(val name: String, val label: String = name)

internal val examples = listOf(
    Example("music-voice-note", "Talking over music"),
    Example("street-voice-note"),
    Example("street-reminder"),
    Example("wind-thanks"),
)
