package com.example.srt_app.evaluation

import android.content.Context
import com.example.srt_app.ml.AndroidFrontEnd

internal fun createVariantFrameLandmarker(
    context: Context,
    frontEnd: AndroidFrontEnd,
    handConfidence: Float,
): CslDailyFrameLandmarker? {
    require(frontEnd == AndroidFrontEnd.THREE_TASKS) {
        "three-task APK cannot run front end ${frontEnd.manifestName}"
    }
    return null
}
