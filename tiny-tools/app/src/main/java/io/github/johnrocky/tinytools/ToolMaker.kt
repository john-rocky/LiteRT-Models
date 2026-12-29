package io.github.johnrocky.tinytools

interface ToolMaker {
    fun prepare(kind: Kind?)
    /** [onKind] gets the kind as soon as it is known, before the instructions of that kind are read. */
    fun ahead(wish: String, stopped: () -> Boolean = { false }, onKind: (Kind) -> Unit = {})
    fun make(wish: String, stopped: () -> Boolean = { false }, onKind: (Kind) -> Unit = {}, onText: (String) -> Unit = {}): Maker.Made
    fun change(kind: Kind, json: String, words: String, stopped: () -> Boolean = { false }, onText: (String) -> Unit = {}): Maker.Made
    fun stop()
}
