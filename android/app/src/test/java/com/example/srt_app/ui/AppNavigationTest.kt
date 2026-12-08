package com.example.srt_app.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class AppNavigationTest {
    @Test
    fun `settings back returns to profile`() {
        assertEquals("profile", settingsBackDestination())
    }

    @Test
    fun `back gesture walks through the actual screen history`() {
        val navigator = ScreenNavigator(start = "home")

        navigator.navigateTo("profile")
        navigator.navigateTo("auth")
        navigator.navigateTo("register")

        assertEquals("auth", navigator.navigateBack())
        assertEquals("profile", navigator.navigateBack())
        assertEquals("home", navigator.navigateBack())
    }

    @Test
    fun `navigating to the current screen does not duplicate history`() {
        val navigator = ScreenNavigator(start = "home")

        navigator.navigateTo("profile")
        navigator.navigateTo("profile")

        assertEquals("home", navigator.navigateBack())
    }

    @Test
    fun `successful authentication clears auth screens from history`() {
        val navigator = ScreenNavigator(start = "home")
        navigator.navigateTo("profile")
        navigator.navigateTo("auth")
        navigator.navigateTo("register")

        navigator.resetTo("profile", backDestination = "home")

        assertEquals("home", navigator.navigateBack())
    }

    @Test
    fun `navigator tracks forward backward and replace directions for transitions`() {
        val navigator = ScreenNavigator(start = "home")

        navigator.navigateTo("profile")
        assertEquals(NavigationDirection.Forward, navigator.lastDirection)

        navigator.navigateTo("settings")
        assertEquals(NavigationDirection.Forward, navigator.lastDirection)

        navigator.navigateBack()
        assertEquals(NavigationDirection.Backward, navigator.lastDirection)

        navigator.resetTo("home", backDestination = "home")
        assertEquals(NavigationDirection.Backward, navigator.lastDirection)
    }
}
