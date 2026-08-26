package com.example.srt_app.ui

internal fun settingsBackDestination(): String = "profile"

internal class ScreenNavigator(start: String) {
    private val history = ArrayDeque<String>()

    var current: String = start
        private set

    fun navigateTo(destination: String): String {
        if (destination != current) {
            history.addLast(current)
            current = destination
        }
        return current
    }

    fun navigateBack(fallback: String = "home"): String {
        current = if (history.isEmpty()) fallback else history.removeLast()
        return current
    }

    fun resetTo(destination: String, backDestination: String = "home"): String {
        history.clear()
        if (destination != backDestination) {
            history.addLast(backDestination)
        }
        current = destination
        return current
    }
}
