package com.example.srt_app.evaluation

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LatestFrameSlotTest {
    @Test
    fun `new frame replaces and releases the pending frame`() {
        val released = mutableListOf<Int>()
        val slot = LatestFrameSlot<Int>(released::add)

        assertTrue(slot.offerFrame(1))
        assertTrue(slot.offerFrame(2))

        assertEquals(listOf(1), released)
        assertEquals(1L, slot.queueReplacements)
        assertEquals(1, slot.maxQueueDepth)
        assertEquals(LatestFrameEvent.Frame(2), slot.poll())
        assertNull(slot.poll())
    }

    @Test
    fun `end of stream follows the newest retained frame`() {
        val released = mutableListOf<Int>()
        val slot = LatestFrameSlot<Int>(released::add)
        slot.offerFrame(1)
        slot.offerFrame(2)

        assertTrue(slot.signalEndOfStream())

        assertEquals(LatestFrameEvent.Frame(2), slot.poll())
        assertEquals(LatestFrameEvent.EndOfStream, slot.poll())
        assertNull(slot.poll())
        assertFalse(slot.offerFrame(3))
        assertEquals(listOf(1, 3), released)
    }

    @Test
    fun `close releases a pending frame and wakes the slot permanently`() {
        val released = mutableListOf<Int>()
        val slot = LatestFrameSlot<Int>(released::add)
        slot.offerFrame(7)

        slot.close()

        assertEquals(listOf(7), released)
        assertNull(slot.poll())
        assertFalse(slot.offerFrame(8))
        assertEquals(listOf(7, 8), released)
    }
}
