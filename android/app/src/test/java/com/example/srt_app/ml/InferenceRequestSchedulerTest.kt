package com.example.srt_app.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class InferenceRequestSchedulerTest {
    @Test
    fun `idle request dispatches immediately and busy prefixes collapse to latest`() {
        val scheduler = InferenceRequestScheduler()
        val first = scheduler.submit(floatArrayOf(1f), isFinal = false)!!

        assertArrayEquals(floatArrayOf(1f), first.input, 0f)
        assertNull(scheduler.submit(floatArrayOf(2f), isFinal = false))
        assertNull(scheduler.submit(floatArrayOf(3f), isFinal = false))

        val next = scheduler.complete()!!
        assertArrayEquals(floatArrayOf(3f), next.input, 0f)
        assertFalse(next.isFinal)
    }

    @Test
    fun `final request replaces queued provisional work`() {
        val scheduler = InferenceRequestScheduler()
        scheduler.submit(floatArrayOf(1f), isFinal = false)
        scheduler.submit(floatArrayOf(2f), isFinal = false)
        scheduler.submit(floatArrayOf(9f), isFinal = true)

        assertFalse(scheduler.activeShouldBeFinal())
        val next = scheduler.complete()!!

        assertArrayEquals(floatArrayOf(9f), next.input, 0f)
        assertTrue(next.isFinal)
    }

    @Test
    fun `active prefix can be promoted when endpoint has no newer snapshot`() {
        val scheduler = InferenceRequestScheduler()
        scheduler.submit(floatArrayOf(1f), isFinal = false)
        scheduler.submit(floatArrayOf(2f), isFinal = false)

        scheduler.promoteActiveToFinal()

        assertTrue(scheduler.activeShouldBeFinal())
        assertNull(scheduler.complete())
        assertFalse(scheduler.isActive)
    }

    @Test
    fun `new final snapshot wins over an earlier active promotion`() {
        val scheduler = InferenceRequestScheduler()
        scheduler.submit(floatArrayOf(1f), isFinal = false)
        scheduler.promoteActiveToFinal()
        scheduler.submit(floatArrayOf(9f), isFinal = true)

        assertFalse(scheduler.activeShouldBeFinal())
        val next = scheduler.complete()!!
        assertTrue(next.isFinal)
        assertArrayEquals(floatArrayOf(9f), next.input, 0f)
    }
}
