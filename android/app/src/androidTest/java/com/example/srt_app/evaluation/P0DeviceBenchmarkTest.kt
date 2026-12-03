package com.example.srt_app.evaluation

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.ml.CSL_DAILY_CLASS_COUNT
import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.ChineseT5Tokenizer
import com.example.srt_app.ml.CriticalSentenceGuard
import com.example.srt_app.ml.CtcPrefixBeamDecoder
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.LocalSentenceGenerator
import com.example.srt_app.ml.OnnxCslDailyBackend
import com.example.srt_app.ml.OnnxLocalSentenceBackend
import com.example.srt_app.ml.OnnxQwenSentenceBackend
import com.example.srt_app.ml.SentenceRecognition
import com.example.srt_app.ml.SentenceTranslationException
import com.example.srt_app.ml.evaluation.HolisticFeatureFile
import com.example.srt_app.ml.recommendedTorchThreads
import com.google.gson.GsonBuilder
import com.google.gson.JsonParser
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.PyTorchAndroid
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest

/** P0 on-device latency & compatibility probe for vivo S50 (SM8635). */
@RunWith(AndroidJUnit4::class)
class P0DeviceBenchmarkTest {
    private fun copyAsset(assetName: String, outName: String): Pair<File, Long> {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(target.cacheDir, outName)
        val t0 = SystemClock.elapsedRealtime()
        target.assets.open(assetName).use { input ->
            FileOutputStream(file, false).use { output -> input.copyTo(output) }
        }
        return file to (SystemClock.elapsedRealtime() - t0)
    }

    @Test
    fun benchmarkD5RecognizerOnDevice() {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val legacyAsset = "csl_daily_holistic77_conformer3_v2.ptl"
        val legacySha = runCatching {
            target.assets.open("$legacyAsset.manifest.json").bufferedReader(Charsets.UTF_8).use {
                JsonParser.parseReader(it).asJsonObject.get("output_sha256")?.asString
            }
        }.getOrNull()
        val (modelFile, copyMs) = copyAsset(legacyAsset, "p0_d5.ptl")
        val decoder = CtcPrefixBeamDecoder()
        try {
            val tLoad0 = SystemClock.elapsedRealtime()
            val module = LiteModuleLoader.load(modelFile.absolutePath)
            val loadMs = SystemClock.elapsedRealtime() - tLoad0
            Log.i(TAG, "D5_INIT asset=$legacyAsset sha=${legacySha?.take(12)} copy_ms=$copyMs load_ms=$loadMs")
            try {
                for (threads in listOf(1, 2, 4, 5)) {
                    PyTorchAndroid.setNumThreads(threads)
                    // Warmup 32f
                    val warm = Tensor.fromBlob(FloatArray(3 * 32 * CSL_DAILY_POINT_COUNT), longArrayOf(1, 3, 32, CSL_DAILY_POINT_COUNT.toLong(), 1))
                    module.forward(IValue.from(warm)).toTensor()
                    for (frames in listOf(64, 96, 160)) {
                        val buf = FloatArray(3 * frames * CSL_DAILY_POINT_COUNT) { idx -> ((idx % 97) - 48) * 0.01f }
                        val input = Tensor.fromBlob(buf, longArrayOf(1, 3, frames.toLong(), CSL_DAILY_POINT_COUNT.toLong(), 1))
                        val fwdList = mutableListOf<Long>()
                        val decList = mutableListOf<Long>()
                        var outSteps = 0
                        repeat(5) {
                            val t0 = SystemClock.elapsedRealtime()
                            val out = module.forward(IValue.from(input)).toTensor()
                            val t1 = SystemClock.elapsedRealtime()
                            val shape = out.shape()
                            outSteps = shape[1].toInt()
                            val logits = out.dataAsFloatArray
                            decoder.decode(logits, outSteps, CSL_DAILY_CLASS_COUNT)
                            val t2 = SystemClock.elapsedRealtime()
                            fwdList.add(t1 - t0)
                            decList.add(t2 - t1)
                        }
                        fwdList.sort()
                        decList.sort()
                        Log.i(
                            TAG,
                            "D5_BENCH threads=$threads frames=$frames out_steps=$outSteps " +
                                "fwd_med_ms=${fwdList[2]} fwd_min_ms=${fwdList.first()} fwd_max_ms=${fwdList.last()} " +
                                "dec_med_ms=${decList[2]} dec_all=${decList.joinToString(",")}",
                        )
                    }
                }
            } finally {
                module.destroy()
            }
        } finally {
            modelFile.delete()
        }
    }

    @Test
    fun benchmarkLocalT5OnDevice() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        val vocabulary = target.assets.open(LocalSentenceGenerator.VOCAB_ASSET).bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val tokenizer = ChineseT5Tokenizer(
            vocabulary["tokens"].asJsonArray.map { it.asString },
            vocabulary["max_source_tokens"].asInt,
            sourceFormat = vocabulary["source_format"]?.asString ?: "boundaries",
        )
        val parity = instrumentation.context.assets.open("runtime-parity-fixtures.json").bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val fixtures = parity["records"].asJsonArray
        val (modelFile, copyMs) = copyAsset(LocalSentenceGenerator.MODEL_ASSET, "p0_t5.ptl")
        try {
            // Measure cold-start SHA-256 cost on 153 MB file
            val tHash0 = SystemClock.elapsedRealtime()
            val sha = MessageDigest.getInstance("SHA-256")
            modelFile.inputStream().use { stream ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = stream.read(buf)
                    if (n < 0) break
                    if (n > 0) sha.update(buf, 0, n)
                }
            }
            val hashMs = SystemClock.elapsedRealtime() - tHash0
            val tLoad0 = SystemClock.elapsedRealtime()
            val module = LiteModuleLoader.load(modelFile.absolutePath)
            val loadMs = SystemClock.elapsedRealtime() - tLoad0
            Log.i(TAG, "T5_INIT copy_ms=$copyMs sha256_ms=$hashMs load_ms=$loadMs fixtures=${fixtures.size()}")
            try {
                // Probe threads=1, 2, 4, 5 to verify SM8635 optimal concurrency
                for (threads in listOf(4, 5)) {
                    PyTorchAndroid.setNumThreads(threads)
                    Log.i(TAG, "T5_THREAD_START threads=$threads")
                    val times = mutableListOf<Long>()
                    var exactMatches = 0
                    val count = minOf(8, fixtures.size())
                    for (i in 0 until count) {
                        val f = fixtures[i].asJsonObject
                        val ids = f["source_ids"].asJsonArray.map { it.asLong }.toLongArray()
                        val expectedIds = f["expected_ids"].asJsonArray.map { it.asLong }.toLongArray()
                        Log.i(TAG, "T5_STEP_BEGIN threads=$threads idx=$i src_len=${ids.size}")
                        val t0 = SystemClock.elapsedRealtime()
                        val out = module.forward(IValue.from(Tensor.fromBlob(ids, longArrayOf(1, ids.size.toLong()))))
                            .toTensor().dataAsLongArray
                        val dt = SystemClock.elapsedRealtime() - t0
                        val matched = out.contentEquals(expectedIds)
                        if (matched) exactMatches++
                        times.add(dt)
                        val decoded = runCatching { tokenizer.decode(out) }.getOrDefault("<decode_err>")
                        Log.i(TAG, "T5_STEP_DONE threads=$threads idx=$i ms=$dt out_len=${out.size} match=$matched text=$decoded")
                    }
                    val sorted = times.sorted()
                    Log.i(
                        TAG,
                        "T5_SUMMARY threads=$threads n=$count exact=$exactMatches/$count " +
                            "p50_ms=${sorted[sorted.size / 2]} mean_ms=${times.average().toLong()} " +
                            "min_ms=${sorted.first()} max_ms=${sorted.last()}",
                    )
                }
            } finally {
                module.destroy()
            }
        } finally {
            modelFile.delete()
        }
    }

    @Test
    fun benchmarkP2OnnxOnDevice() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        val decoder = CtcPrefixBeamDecoder()

        // 1. D5 ONNX FP16: CPU EP (ARMv9 FP16 MLAS) vs XNNPACK EP across 4T / 5T
        for (useXnnpack in listOf(false, true)) {
            for (threads in listOf(4, 5)) {
                val backend = OnnxCslDailyBackend.load(target, threadCount = threads, useXnnpack = useXnnpack)
                try {
                    // Warmup 32f
                    backend.forward(FloatArray(3 * 32 * CSL_DAILY_POINT_COUNT), 32)
                    for (frames in listOf(64, 96, 160)) {
                        val buf = FloatArray(3 * frames * CSL_DAILY_POINT_COUNT) { idx -> ((idx % 97) - 48) * 0.01f }
                        val fwdList = mutableListOf<Long>()
                        val decList = mutableListOf<Long>()
                        var outSteps = 0
                        repeat(5) {
                            val t0 = SystemClock.elapsedRealtime()
                            val out = backend.forward(buf, frames)
                            val t1 = SystemClock.elapsedRealtime()
                            outSteps = out.timeSteps
                            decoder.decode(out.logits, out.timeSteps, out.classCount)
                            val t2 = SystemClock.elapsedRealtime()
                            fwdList.add(t1 - t0)
                            decList.add(t2 - t1)
                        }
                        fwdList.sort()
                        decList.sort()
                        Log.i(
                            TAG,
                            "ONNX_D5_BENCH ep=${backend.executionProvider} threads=$threads frames=$frames out_steps=$outSteps " +
                                "fwd_med_ms=${fwdList[2]} fwd_min_ms=${fwdList.first()} fwd_max_ms=${fwdList.last()} " +
                                "dec_med_ms=${decList[2]}",
                        )
                    }
                } finally {
                    backend.close()
                }
            }
        }

        // 2. Local T5 ONNX INT8 across threads=4/5 and beam=1/2/4
        val parity = instrumentation.context.assets.open("runtime-parity-fixtures.json").bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val fixtures = parity["records"].asJsonArray
        val count = minOf(8, fixtures.size())
        for (threads in listOf(4, 5)) {
            val t5 = OnnxLocalSentenceBackend.load(target, threadCount = threads)
            try {
                for (beam in listOf(1, 2, 4)) {
                    // Warmup 1 sentence
                    val wIds = fixtures[0].asJsonObject["source_ids"].asJsonArray.map { it.asLong }.toLongArray()
                    t5.generateIds(wIds, beamWidth = beam)
                    val times = mutableListOf<Long>()
                    var exactB4 = 0
                    for (i in 0 until count) {
                        val f = fixtures[i].asJsonObject
                        val ids = f["source_ids"].asJsonArray.map { it.asLong }.toLongArray()
                        val expectedIds = f["expected_ids"].asJsonArray.map { it.asLong }.toLongArray()
                        val t0 = SystemClock.elapsedRealtime()
                        val out = t5.generateIds(ids, beamWidth = beam)
                        val dt = SystemClock.elapsedRealtime() - t0
                        times.add(dt)
                        if (out.contentEquals(expectedIds)) exactB4++
                        if (threads == 5 && beam == 4 && i < 3) {
                            val txt = runCatching { t5.tokenizer.decode(out) }.getOrDefault("<err>")
                            Log.i(TAG, "ONNX_T5_SAMPLE beam=$beam idx=$i ms=$dt text=$txt")
                        }
                    }
                    val sorted = times.sorted()
                    Log.i(
                        TAG,
                        "ONNX_T5_SUMMARY threads=$threads beam=$beam n=$count match_lite_b4=$exactB4/$count " +
                            "p50_ms=${sorted[sorted.size / 2]} mean_ms=${times.average().toLong()} " +
                            "min_ms=${sorted.first()} max_ms=${sorted.last()}",
                    )
                }
            } finally {
                t5.close()
            }
        }
    }

    @Test
    fun evaluateEndToEndSentencesOnDevice(): Unit = runBlocking {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val evalDir = File(target.filesDir, "e2e_eval")
        val manifestFile = File(evalDir, "manifest.json")
        require(manifestFile.isFile) { "Missing staged e2e manifest: ${manifestFile.absolutePath}" }
        val manifest = JsonParser.parseString(manifestFile.readText(Charsets.UTF_8)).asJsonObject
        val samples = manifest.getAsJsonArray("samples")

        val translator = LightweightTranslator(target)
        val t5 = OnnxLocalSentenceBackend.load(
            target,
            recommendedTorchThreads(Runtime.getRuntime().availableProcessors()),
        )
        val records = ArrayList<Map<String, Any?>>(samples.size())
        try {
            require(translator.initialize()) { "Translator init failed: ${translator.initializationFailure()}" }
            // Warmup T5 once
            t5.generateIds(t5.tokenizer.encode(SentenceRecognition("你好")), beamWidth = 2)

            for (i in 0 until samples.size()) {
                val item = samples[i].asJsonObject
                val sampleId = item["sample_id"].asString
                val refGloss = item["reference_gloss"].asString
                val refSentence = item["reference_sentence"].asString
                val featureFile = File(evalDir, item["feature_file"].asString)
                val feature = featureFile.inputStream().use { HolisticFeatureFile.read(it) }

                val t0 = SystemClock.elapsedRealtime()
                val rec = translator.translate(feature.channelFirstValues)
                val d5Ms = SystemClock.elapsedRealtime() - t0

                val predictedGloss = rec.text.trim()
                var rawB2 = ""
                var rawB4 = ""
                var t5B2Ms = 0L
                var t5B4Ms = 0L
                var guardFailureB2: String? = null
                var guardFailureB4: String? = null

                if (predictedGloss.isNotBlank()) {
                    val evidence = rec.toSentenceRecognition()
                    val modelInput = if (t5.useAlternatives) evidence else evidence.copy(alternatives = emptyList())
                    val srcIds = t5.tokenizer.encode(modelInput)

                    val tb2 = SystemClock.elapsedRealtime()
                    val outB2 = t5.generateIds(srcIds, beamWidth = 2)
                    t5B2Ms = SystemClock.elapsedRealtime() - tb2
                    rawB2 = runCatching { t5.tokenizer.decode(outB2) }.getOrDefault("")
                    guardFailureB2 = if (rawB2.isBlank()) {
                        "Empty"
                    } else {
                        CriticalSentenceGuard.validate(
                            predictedGloss,
                            rawB2,
                            evidence.alternatives.map { it.gloss to it.relativeWeight },
                        )?.name
                    }

                    val tb4 = SystemClock.elapsedRealtime()
                    val outB4 = t5.generateIds(srcIds, beamWidth = 4)
                    t5B4Ms = SystemClock.elapsedRealtime() - tb4
                    rawB4 = runCatching { t5.tokenizer.decode(outB4) }.getOrDefault("")
                    guardFailureB4 = if (rawB4.isBlank()) {
                        "Empty"
                    } else {
                        CriticalSentenceGuard.validate(
                            predictedGloss,
                            rawB4,
                            evidence.alternatives.map { it.gloss to it.relativeWeight },
                        )?.name
                    }
                } else {
                    guardFailureB2 = "BlankGloss"
                    guardFailureB4 = "BlankGloss"
                }

                records.add(
                    mapOf(
                        "sample_id" to sampleId,
                        "frames" to feature.frameCount,
                        "reference_gloss" to refGloss,
                        "reference_sentence" to refSentence,
                        "predicted_gloss" to predictedGloss,
                        "confidence" to rec.confidence,
                        "d5_ms" to d5Ms,
                        "t5_b2_ms" to t5B2Ms,
                        "t5_b4_ms" to t5B4Ms,
                        "raw_b2" to rawB2,
                        "guard_b2" to guardFailureB2,
                        "raw_b4" to rawB4,
                        "guard_b4" to guardFailureB4,
                    ),
                )
                if ((i + 1) % 10 == 0 || i == samples.size() - 1) {
                    Log.i(TAG, "E2E_PROGRESS ${i + 1}/${samples.size()} id=$sampleId d5=${d5Ms}ms t5_b2=${t5B2Ms}ms out=$rawB2")
                }
            }
        } finally {
            t5.close()
            translator.close()
        }

        val outFile = File(evalDir, "results.json")
        outFile.writeText(
            GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create().toJson(mapOf("records" to records)),
            Charsets.UTF_8,
        )
        Log.i(TAG, "E2E_DONE count=${records.size} path=${outFile.absolutePath}")
    }

    @Test
    fun evaluateQwenEndToEndSentencesOnDevice(): Unit = runBlocking {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val evalDir = File(target.filesDir, "e2e_eval")
        val manifestFile = File(evalDir, "manifest.json")
        require(manifestFile.isFile) { "Missing staged e2e manifest: ${manifestFile.absolutePath}" }
        val manifest = JsonParser.parseString(manifestFile.readText(Charsets.UTF_8)).asJsonObject
        val samples = manifest.getAsJsonArray("samples")

        val threads = recommendedTorchThreads(Runtime.getRuntime().availableProcessors())
        val translator = LightweightTranslator(target)
        val qwen = OnnxQwenSentenceBackend.load(target, threads)
        val records = ArrayList<Map<String, Any?>>(samples.size())
        try {
            require(translator.initialize()) { "Translator init failed: ${translator.initializationFailure()}" }
            // Warmup Qwen2.5 once
            val warm = qwen.generateSentence("你好")
            Log.i(TAG, "QWEN_WARMUP threads=$threads ms=${warm.totalMs} prefill=${warm.prefillMs} decode=${warm.decodeMs} out=${warm.text}")

            for (i in 0 until samples.size()) {
                val item = samples[i].asJsonObject
                val sampleId = item["sample_id"].asString
                val refGloss = item["reference_gloss"].asString
                val refSentence = item["reference_sentence"].asString
                val featureFile = File(evalDir, item["feature_file"].asString)
                val feature = featureFile.inputStream().use { HolisticFeatureFile.read(it) }

                val t0 = SystemClock.elapsedRealtime()
                val rec = translator.translate(feature.channelFirstValues)
                val d5Ms = SystemClock.elapsedRealtime() - t0

                val predictedGloss = rec.text.trim()
                var rawQwen = ""
                var qwenTotalMs = 0L
                var qwenPrefillMs = 0L
                var qwenDecodeMs = 0L
                var qwenOutTokens = 0
                var guardFailure: String? = null

                if (predictedGloss.isNotBlank()) {
                    val evidence = rec.toSentenceRecognition()
                    val res = qwen.generateSentence(predictedGloss)
                    rawQwen = res.text
                    qwenTotalMs = res.totalMs
                    qwenPrefillMs = res.prefillMs
                    qwenDecodeMs = res.decodeMs
                    qwenOutTokens = res.generatedTokens
                    guardFailure = if (rawQwen.isBlank()) {
                        "Empty"
                    } else {
                        CriticalSentenceGuard.validate(
                            predictedGloss,
                            rawQwen,
                            evidence.alternatives.map { it.gloss to it.relativeWeight },
                        )?.name
                    }
                } else {
                    guardFailure = "BlankGloss"
                }

                records.add(
                    mapOf(
                        "sample_id" to sampleId,
                        "frames" to feature.frameCount,
                        "reference_gloss" to refGloss,
                        "reference_sentence" to refSentence,
                        "predicted_gloss" to predictedGloss,
                        "confidence" to rec.confidence,
                        "d5_ms" to d5Ms,
                        "qwen_ms" to qwenTotalMs,
                        "qwen_prefill_ms" to qwenPrefillMs,
                        "qwen_decode_ms" to qwenDecodeMs,
                        "qwen_out_tokens" to qwenOutTokens,
                        "raw_qwen" to rawQwen,
                        "guard_qwen" to guardFailure,
                    ),
                )
                if ((i + 1) % 5 == 0 || i == samples.size() - 1) {
                    Log.i(
                        TAG,
                        "QWEN_E2E_PROGRESS ${i + 1}/${samples.size()} id=$sampleId d5=${d5Ms}ms " +
                            "qwen=${qwenTotalMs}ms(p=${qwenPrefillMs},d=${qwenDecodeMs},tok=$qwenOutTokens) out=$rawQwen",
                    )
                }
            }
        } finally {
            qwen.close()
            translator.close()
        }

        val outFile = File(evalDir, "results_qwen.json")
        outFile.writeText(
            GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create().toJson(mapOf("records" to records)),
            Charsets.UTF_8,
        )
        Log.i(TAG, "QWEN_E2E_DONE count=${records.size} path=${outFile.absolutePath}")
    }

    private companion object {
        const val TAG = "P0Bench"
    }
}
