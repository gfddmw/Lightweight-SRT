package com.example.srt_app.ml

import android.content.Context
import org.json.JSONObject

/** Metadata emitted beside the Lite model to prevent an unsafe runtime mismatch. */
internal data class CslDailyDeploymentManifest(
    val androidLiteRuntimeVersion: String?,
    val modelSha256: String?,
) {
    companion object {
        fun load(context: Context): CslDailyDeploymentManifest {
            val json = context.assets.open(CSL_DAILY_MODEL_MANIFEST_ASSET)
                .bufferedReader(Charsets.UTF_8)
                .use { it.readText() }
            val payload = JSONObject(json)
            return CslDailyDeploymentManifest(
                androidLiteRuntimeVersion = payload.optString(
                    "android_lite_runtime_version",
                ).takeIf(String::isNotBlank),
                modelSha256 = payload.optString("output_sha256").takeIf(String::isNotBlank),
            )
        }
    }
}
