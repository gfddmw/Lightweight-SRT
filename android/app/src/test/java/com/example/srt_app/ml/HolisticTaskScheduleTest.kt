package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class HolisticTaskScheduleTest {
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
}
