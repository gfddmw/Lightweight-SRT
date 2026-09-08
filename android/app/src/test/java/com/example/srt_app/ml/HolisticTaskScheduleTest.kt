package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class HolisticTaskScheduleTest {
    @Test
    fun `default schedule refreshes pose every third and face every fifth frame`() {
        val schedule = HolisticTaskSchedule()
        val decisions = List(11) { schedule.next() }

        assertEquals(List(11) { true }, decisions.map { it.runHands })
        assertEquals(
            listOf(true, false, false, true, false, false, true, false, false, true, false),
            decisions.map { it.runPose },
        )
        assertEquals(
            listOf(true, false, false, false, false, true, false, false, false, false, true),
            decisions.map { it.runFace },
        )
    }

    @Test
    fun `hands run every frame while pose and face refresh sparsely`() {
        val schedule = HolisticTaskSchedule(poseInterval = 2, faceInterval = 3)

        val decisions = List(7) { schedule.next() }

        assertEquals(List(7) { true }, decisions.map { it.runHands })
        assertEquals(
            listOf(true, false, true, false, true, false, true),
            decisions.map { it.runPose },
        )
        assertEquals(
            listOf(true, false, false, true, false, false, true),
            decisions.map { it.runFace },
        )
    }

    @Test
    fun `newly detected hands force an immediate auxiliary refresh`() {
        val schedule = HolisticTaskSchedule(poseInterval = 3, faceInterval = 5)
        schedule.next()

        val forced = schedule.next(forceAuxiliary = true)

        assertEquals(true, forced.runHands)
        assertEquals(true, forced.runPose)
        assertEquals(true, forced.runFace)
    }
}
