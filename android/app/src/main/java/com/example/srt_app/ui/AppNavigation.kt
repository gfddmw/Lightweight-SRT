package com.example.srt_app.ui

internal fun settingsBackDestination(): String = "profile"

internal enum class NavigationDirection {
    Forward,
    Backward,
    Replace,
}

internal class ScreenNavigator(start: String) {
    private val history = ArrayDeque<String>()

    var current: String = start
        private set

    var lastDirection: NavigationDirection = NavigationDirection.Replace
        private set

    fun navigateTo(destination: String): String {
        if (destination != current) {
            history.addLast(current)
            current = destination
            lastDirection = NavigationDirection.Forward
        }
        return current
    }

    fun navigateBack(fallback: String = "home"): String {
        val next = if (history.isEmpty()) fallback else history.removeLast()
        if (next != current) {
            lastDirection = NavigationDirection.Backward
        }
        current = next
        return current
    }

    fun resetTo(destination: String, backDestination: String = "home"): String {
        val previous = current
        history.clear()
        if (destination != backDestination) {
            history.addLast(backDestination)
        }
        current = destination
        lastDirection = when {
            destination == previous -> NavigationDirection.Replace
            destination == backDestination -> NavigationDirection.Backward
            else -> NavigationDirection.Replace
        }
        return current
    }
}
