package com.example.srt_app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

/**
 * ONNX Runtime Mobile backend for Stage D5 holistic77 recognizer (FP16 weights, FP32 I/O).
 *
 * Prefers zero-copy mmap directly from uncompressed APK assets (no duplicate 50 MB copy in filesDir)
 * and falls back to verified staging if the asset is compressed.
 */
internal class OnnxCslDailyBackend(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val executionProvider: String,
    val assetName: String,
    val decoderConfig: CtcDecoderConfig = CSL_DAILY_DECODER_CONFIG,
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
        const val ONNX_MODEL_ASSET = "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx"
        const val ONNX_MANIFEST_ASSET = "$ONNX_MODEL_ASSET.manifest.json"

        internal fun parseDecoderConfig(manifestObj: com.google.gson.JsonObject?): CtcDecoderConfig {
            val dec = manifestObj?.getAsJsonObject("decoder") ?: return CSL_DAILY_DECODER_CONFIG
            return runCatching {
                CtcDecoderConfig(
                    blankId = dec.get("blank_id")?.asInt ?: CSL_DAILY_DECODER_CONFIG.blankId,
                    tokenMinId = dec.get("token_min_id")?.asInt ?: CSL_DAILY_DECODER_CONFIG.tokenMinId,
                    tokenMaxId = dec.get("token_max_id")?.asInt ?: CSL_DAILY_DECODER_CONFIG.tokenMaxId,
                    temperature = dec.get("temperature")?.asFloat ?: CSL_DAILY_DECODER_CONFIG.temperature,
                    blankBias = dec.get("blank_bias")?.asFloat ?: CSL_DAILY_DECODER_CONFIG.blankBias,
                    beamWidth = dec.get("beam_width")?.asInt ?: CSL_DAILY_DECODER_CONFIG.beamWidth,
                    tokenTopK = dec.get("token_top_k")?.asInt ?: CSL_DAILY_DECODER_CONFIG.tokenTopK,
                )
            }.getOrDefault(CSL_DAILY_DECODER_CONFIG)
        }

        fun isAvailable(context: Context): Boolean = runCatching {
            context.assets.list("")?.contains(ONNX_MODEL_ASSET) == true
        }.getOrDefault(false)

        fun load(
            context: Context,
            threadCount: Int,
            useXnnpack: Boolean = true,
        ): OnnxCslDailyBackend {
            val startedAt = SystemClock.elapsedRealtime()
            val manifestObj = runCatching {
                context.assets.open(ONNX_MANIFEST_ASSET).bufferedReader(Charsets.UTF_8).use {
                    JsonParser.parseReader(it).asJsonObject
                }
            }.getOrNull()
            val manifestSha = manifestObj?.get("model_sha256")?.asString
            val expectedBytes = manifestObj?.get("model_bytes")?.asLong
            val decoderConfig = parseDecoderConfig(manifestObj)

            val env = OrtEnvironment.getEnvironment()
            var providerUsed = "cpu"
            var loadMode = "mmap"
            val mappedBuffer = tryMapUncompressedAsset(context, ONNX_MODEL_ASSET)
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val loadStart = SystemClock.elapsedRealtime()
            val session = if (mappedBuffer != null) {
                createSessionFromBuffer(env, mappedBuffer, threadCount, useXnnpack) { providerUsed = it }
            } else {
                loadMode = "staged_file"
                val modelPath = prepareAssetFile(context, ONNX_MODEL_ASSET, manifestSha, expectedBytes)
                createSessionFromPath(env, modelPath, threadCount, useXnnpack) { providerUsed = it }
            }
            val loadMs = SystemClock.elapsedRealtime() - loadStart
            Log.i(
                PERF_TAG,
                "onnx_d5_init asset=$ONNX_MODEL_ASSET ep=$providerUsed mode=$loadMode threads=$threadCount " +
                    "asset_ms=$assetMs load_ms=$loadMs temp=${decoderConfig.temperature} " +
                    "bias=${decoderConfig.blankBias} beam=${decoderConfig.beamWidth}",
            )
            return OnnxCslDailyBackend(env, session, providerUsed, ONNX_MODEL_ASSET, decoderConfig)
        }

        internal fun tryMapUncompressedAsset(context: Context, assetName: String): ByteBuffer? = runCatching {
            context.assets.openFd(assetName).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        }.getOrNull()

        private fun createSessionFromBuffer(
            env: OrtEnvironment,
            buffer: ByteBuffer,
            threadCount: Int,
            useXnnpack: Boolean,
            onProvider: (String) -> Unit,
        ): OrtSession {
            if (useXnnpack) {
                runCatching {
                    OrtSession.SessionOptions().use { opts ->
                        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        opts.setIntraOpNumThreads(threadCount)
                        opts.setInterOpNumThreads(1)
                        opts.addXnnpack(mapOf("intra_op_num_threads" to threadCount.toString()))
                        onProvider("xnnpack")
                        return env.createSession(buffer, opts)
                    }
                }.onFailure {
                    Log.w(TAG, "XNNPACK EP unavailable for D5; falling back to CPU EP", it)
                }
            }
            OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(threadCount)
                opts.setInterOpNumThreads(1)
                onProvider("cpu")
                return env.createSession(buffer, opts)
            }
        }

        private fun createSessionFromPath(
            env: OrtEnvironment,
            modelPath: String,
            threadCount: Int,
            useXnnpack: Boolean,
            onProvider: (String) -> Unit,
        ): OrtSession {
            if (useXnnpack) {
                runCatching {
                    OrtSession.SessionOptions().use { opts ->
                        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        opts.setIntraOpNumThreads(threadCount)
                        opts.setInterOpNumThreads(1)
                        opts.addXnnpack(mapOf("intra_op_num_threads" to threadCount.toString()))
                        onProvider("xnnpack")
                        return env.createSession(modelPath, opts)
                    }
                }.onFailure {
                    Log.w(TAG, "XNNPACK EP unavailable for D5; falling back to CPU EP", it)
                }
            }
            OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(threadCount)
                opts.setInterOpNumThreads(1)
                onProvider("cpu")
                return env.createSession(modelPath, opts)
            }
        }

        internal fun prepareAssetFile(
            context: Context,
            assetName: String,
            expectedHash: String?,
            expectedBytes: Long? = null,
        ): String {
            val file = File(context.filesDir, assetName)
            val versionFile = File(context.filesDir, "$assetName.sha256")
            val cachedHash = runCatching {
                if (versionFile.isFile) versionFile.readText(Charsets.UTF_8).trim() else null
            }.getOrNull()
            val sizeValid = file.isFile && file.length() > 0L && (expectedBytes == null || file.length() == expectedBytes)
            if (sizeValid && expectedHash != null && cachedHash == expectedHash) {
                return file.absolutePath
            }
            val tmp = File(context.filesDir, "$assetName.tmp")
            val digest = MessageDigest.getInstance("SHA-256")
            context.assets.open(assetName).use { input ->
                FileOutputStream(tmp, false).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buf)
                        if (read < 0) break
                        if (read > 0) {
                            digest.update(buf, 0, read)
                            output.write(buf, 0, read)
                        }
                    }
                }
            }
            val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
            if (expectedHash != null && actualHash != expectedHash) {
                tmp.delete()
                error("ONNX asset $assetName SHA-256 mismatch")
            }
            if (file.exists() && !file.delete()) {
                tmp.delete()
                error("Unable to replace staged ONNX asset $assetName")
            }
            check(tmp.renameTo(file)) { "Unable to stage ONNX asset $assetName" }
            if (expectedHash != null) versionFile.writeText(expectedHash, Charsets.UTF_8)
            return file.absolutePath
        }
    }
}
