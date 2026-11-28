package com.example.srt_app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer

/**
 * ONNX Runtime Mobile backend for Stage D5 holistic77 recognizer (FP16 weights, FP32 I/O).
 *
 * Uses ARMv8.2/v9 hardware FP16 / XNNPACK acceleration on Snapdragon 8s Gen 3 while preserving
 * the exact `[1, 3, T, 77, 1] -> [1, T', 2005]` contract.
 */
internal class OnnxCslDailyBackend(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val executionProvider: String,
    val assetName: String,
) : AutoCloseable {

    data class LogitsOutput(
        val logits: FloatArray,
        val timeSteps: Int,
        val classCount: Int,
    )

    fun forward(framesFeature: FloatArray, frameCount: Int): LogitsOutput {
        val shape = longArrayOf(1L, 3L, frameCount.toLong(), CSL_DAILY_POINT_COUNT.toLong(), 1L)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(framesFeature), shape).use { inputTensor ->
            session.run(mapOf(INPUT_NAME to inputTensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val outShape = outTensor.info.shape
                require(outShape.size == 3 && outShape[0] == 1L && outShape[2] == CSL_DAILY_CLASS_COUNT.toLong()) {
                    "Unexpected ONNX CSL-Daily logits shape: ${outShape.contentToString()}"
                }
                val timeSteps = outShape[1].toInt()
                val classCount = outShape[2].toInt()
                val fb = outTensor.floatBuffer
                val logits = FloatArray(fb.remaining())
                fb.get(logits)
                return LogitsOutput(logits, timeSteps, classCount)
            }
        }
    }

    override fun close() {
        runCatching { session.close() }
            .onFailure { Log.e(TAG, "Unable to close ONNX D5 session", it) }
    }

    companion object {
        private const val TAG = "OnnxCslDailyBackend"
        private const val PERF_TAG = "SRTPerf"
        private const val INPUT_NAME = "joints"
        const val ONNX_MODEL_ASSET = "csl_daily_holistic77_conformer3_v2_fp16.onnx"
        const val ONNX_MANIFEST_ASSET = "$ONNX_MODEL_ASSET.manifest.json"

        fun isAvailable(context: Context): Boolean = runCatching {
            context.assets.list("")?.contains(ONNX_MODEL_ASSET) == true
        }.getOrDefault(false)

        fun load(
            context: Context,
            threadCount: Int,
            useXnnpack: Boolean = false,
        ): OnnxCslDailyBackend {
            val startedAt = SystemClock.elapsedRealtime()
            val manifestSha = runCatching {
                context.assets.open(ONNX_MANIFEST_ASSET).bufferedReader(Charsets.UTF_8).use {
                    JsonParser.parseReader(it).asJsonObject["model_sha256"]?.asString
                }
            }.getOrNull()
            val modelPath = prepareAssetFile(context, ONNX_MODEL_ASSET, manifestSha)
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val env = OrtEnvironment.getEnvironment()
            val loadStart = SystemClock.elapsedRealtime()
            var providerUsed = "cpu"
            val session = createSession(env, modelPath, threadCount, useXnnpack) { providerUsed = it }
            val loadMs = SystemClock.elapsedRealtime() - loadStart
            Log.i(
                PERF_TAG,
                "onnx_d5_init asset=$ONNX_MODEL_ASSET ep=$providerUsed threads=$threadCount " +
                    "asset_ms=$assetMs load_ms=$loadMs",
            )
            return OnnxCslDailyBackend(env, session, providerUsed, ONNX_MODEL_ASSET)
        }

        private fun createSession(
            env: OrtEnvironment,
            modelPath: String,
            threadCount: Int,
            useXnnpack: Boolean,
            onProvider: (String) -> Unit,
        ): OrtSession {
            if (useXnnpack) {
                runCatching {
                    val opts = OrtSession.SessionOptions().apply {
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        setIntraOpNumThreads(threadCount)
                        setInterOpNumThreads(1)
                        addXnnpack(mapOf("intra_op_num_threads" to threadCount.toString()))
                    }
                    onProvider("xnnpack")
                    return env.createSession(modelPath, opts)
                }.onFailure {
                    Log.w(TAG, "XNNPACK EP unavailable for D5; falling back to CPU EP", it)
                }
            }
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(threadCount)
                setInterOpNumThreads(1)
            }
            onProvider("cpu")
            return env.createSession(modelPath, opts)
        }

        private fun prepareAssetFile(context: Context, assetName: String, expectedHash: String?): String {
            val file = File(context.filesDir, assetName)
            val versionFile = File(context.filesDir, "$assetName.sha256")
            val cachedHash = runCatching {
                if (versionFile.isFile) versionFile.readText(Charsets.UTF_8).trim() else null
            }.getOrNull()
            if (file.isFile && file.length() > 0L && expectedHash != null && cachedHash == expectedHash) {
                return file.absolutePath
            }
            val tmp = File(context.filesDir, "$assetName.tmp")
            context.assets.open(assetName).use { input ->
                FileOutputStream(tmp, false).use { output -> input.copyTo(output) }
            }
            check(tmp.renameTo(file)) { "Unable to stage ONNX asset $assetName" }
            if (expectedHash != null) versionFile.writeText(expectedHash, Charsets.UTF_8)
            return file.absolutePath
        }
    }
}
