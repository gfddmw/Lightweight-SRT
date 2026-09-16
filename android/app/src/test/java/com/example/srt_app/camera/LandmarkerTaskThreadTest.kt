package com.example.srt_app.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class LandmarkerTaskThreadTest {
    @Test
    fun `create invoke and close all run on the dedicated thread`() {
        val callerThreadId = Thread.currentThread().id
        val taskThread = LandmarkerTaskThread("test-landmarker")

        val createThreadId = taskThread.call { Thread.currentThread().id }
        val invokeThreadId = taskThread.call { Thread.currentThread().id }
        var closeThreadId = -1L
        taskThread.closeWith { closeThreadId = Thread.currentThread().id }

        assertNotEquals(callerThreadId, createThreadId)
        assertEquals(createThreadId, invokeThreadId)
        assertEquals(createThreadId, closeThreadId)
    }
}
