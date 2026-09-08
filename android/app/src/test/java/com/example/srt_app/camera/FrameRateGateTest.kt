package com.example.srt_app.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameRateGateTest {
    @Test
    fun `idle cadence slows to five fps and active transition is immediate`() {
        val gate = FrameRateGate(
            activeFramesPerSecond = 15.0,
            idleFramesPerSecond = 5.0,
        )

        assertTrue(gate.shouldProcess(0L, active = false))
        assertFalse(gate.shouldProcess(100_000_000L, active = false))
        assertTrue(gate.shouldProcess(200_000_000L, active = false))
        assertTrue(gate.shouldProcess(233_333_333L, active = true))
        assertFalse(gate.shouldProcess(266_666_667L, active = true))
        assertTrue(gate.shouldProcess(300_000_000L, active = true))
    }

    @Test
    fun `fifteen fps gate selects alternating frames from thirty fps input`() {
        val gate = FrameRateGate(targetFramesPerSecond = 15.0)

        val accepted = listOf(0L, 33_333_333L, 66_666_667L, 100_000_000L)
            .map(gate::shouldProcess)

        assertEquals(listOf(true, false, true, false), accepted)
    }

    @Test
    fun `gate keeps a stable cadence instead of accumulating timestamp drift`() {
        val gate = FrameRateGate(targetFramesPerSecond = 10.0)

        assertTrue(gate.shouldProcess(0L))
        assertFalse(gate.shouldProcess(99_000_000L))
        assertTrue(gate.shouldProcess(101_000_000L))
        assertFalse(gate.shouldProcess(199_000_000L))
        assertTrue(gate.shouldProcess(201_000_000L))
    }

    @Test
    fun `backwards camera timestamp starts a fresh cadence`() {
        val gate = FrameRateGate(targetFramesPerSecond = 15.0)
        assertTrue(gate.shouldProcess(1_000_000_000L))
        assertFalse(gate.shouldProcess(1_010_000_000L))

        assertTrue(gate.shouldProcess(5_000_000L))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `target fps must be positive`() {
        FrameRateGate(targetFramesPerSecond = 0.0)
    }
}
