package com.example.srt_app.ml

import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.example.srt_app.camera.CameraLandmarkerDelegate
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CameraHolisticBackendFactoryTest {
    @Test
    fun createsIntegratedHolisticBackendForCameraCanary() {
        assertEquals("holistic_canary", CameraHolisticBackendFactory.frontEndName)
        val backend = CameraHolisticBackendFactory.create(
            context = ApplicationProvider.getApplicationContext(),
            handConfidence = 0.3f,
            delegate = CameraLandmarkerDelegate.CPU,
            resultListener = { _, input -> input.close() },
            errorListener = { throw AssertionError(it) },
        )

        assertNotNull(backend)
        backend!!.close()
    }
}
