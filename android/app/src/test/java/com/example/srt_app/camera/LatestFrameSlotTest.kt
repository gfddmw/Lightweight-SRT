package com.example.srt_app.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LatestFrameSlotTest {
    @Test
    fun `offer replaces the single pending frame and take transfers ownership`() {
        val slot = LatestFrameSlot<String>()

        assertNull(slot.offer("first"))
        assertEquals(1, slot.depth)
        assertEquals("first", slot.offer("latest"))
        assertEquals(1, slot.depth)
        assertEquals("latest", slot.take())
        assertEquals(0, slot.depth)
        assertNull(slot.take())
    }

    @Test
    fun `clear returns the retained frame for explicit close`() {
        val slot = LatestFrameSlot<String>()
        slot.offer("pending")

        assertEquals("pending", slot.clear())
        assertEquals(0, slot.depth)
    }
}
