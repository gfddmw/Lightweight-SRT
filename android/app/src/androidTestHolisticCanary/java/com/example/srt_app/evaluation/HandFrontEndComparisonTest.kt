package com.example.srt_app.evaluation

import android.graphics.Bitmap
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.example.srt_app.ml.AndroidFrontEnd
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class HandFrontEndComparisonTest {
    @Test
    fun integratedHolisticHandlesNoPersonFramesAtEveryRightAngleRotation() {
        val context = ApplicationProvider.getApplicationContext<android.content.Context>()
        val bitmap = Bitmap.createBitmap(64, 48, Bitmap.Config.ARGB_8888)
        val landmarker = createVariantFrameLandmarker(
            context = context,
            frontEnd = AndroidFrontEnd.HOLISTIC_CANARY,
            handConfidence = 0.3f,
        )
        val image = BitmapImageBuilder(bitmap).build()

        try {
            requireNotNull(landmarker).use { detector ->
                listOf(0, 90, 180, 270).forEachIndexed { index, rotation ->
                    val result = detector.detect(
                        image = image,
                        imageProcessingOptions = ImageProcessingOptions.builder()
                            .setRotationDegrees(rotation)
                            .build(),
                        timestampMs = index * 100L,
                    )
                    assertTrue(result.leftHand.isNullOrEmpty())
                    assertTrue(result.rightHand.isNullOrEmpty())
                    assertTrue(result.face.isNullOrEmpty())
                }
            }
        } finally {
            image.close()
            bitmap.recycle()
        }
    }
}
