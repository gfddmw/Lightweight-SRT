package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class AndroidFrontEndTest {
    @Test
    fun parsesPersistedThreeTaskAndHolisticCanaryNames() {
        assertEquals(AndroidFrontEnd.THREE_TASKS, AndroidFrontEnd.fromManifest("three_tasks"))
        assertEquals(
            AndroidFrontEnd.HOLISTIC_CANARY,
            AndroidFrontEnd.fromManifest("holistic_canary"),
        )
    }

    @Test
    fun rejectsUnknownFrontEndInsteadOfSilentlyChangingTheOracle() {
        assertThrows(IllegalArgumentException::class.java) {
            AndroidFrontEnd.fromManifest("unknown")
        }
    }

    @Test
    fun prerecordedVideoUsesBitmapInputForBothFrontEnds() {
        assertEquals(
            AndroidFrameInputPath.BITMAP_SCALAR,
            AndroidFrontEnd.THREE_TASKS.frameInputPath,
        )
        assertEquals(
            AndroidFrameInputPath.BITMAP_SCALAR,
            AndroidFrontEnd.HOLISTIC_CANARY.frameInputPath,
        )
    }
}
