package com.example.srt_app.evaluation

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.CriticalSentenceGuard
import com.example.srt_app.ml.CtcPrefixBeamDecoder
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.OnnxCslDailyBackend
import com.example.srt_app.ml.OnnxLocalSentenceBackend
import com.example.srt_app.ml.SentenceRecognition
import com.example.srt_app.ml.evaluation.HolisticFeatureFile
import com.example.srt_app.ml.recommendedTorchThreads
import com.google.gson.GsonBuilder
import com.google.gson.JsonParser
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** On-device ONNX Runtime Mobile latency & end-to-end benchmark suite. */
@RunWith(AndroidJUnit4::class)
class P0DeviceBenchmarkTest {
    @Test
    fun benchmarkP2OnnxOnDevice() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        val decoder = CtcPrefixBeamDecoder()

        // 1. Acoustic ONNX INT8 QDQ: CPU EP vs XNNPACK EP across 4T / 5T
        for (useXnnpack in listOf(false, true)) {
            for (threads in listOf(4, 5)) {
                val backend = OnnxCslDailyBackend.load(target, threadCount = threads, useXnnpack = useXnnpack)
                try {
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

    private companion object {
        const val TAG = "P0Bench"
    }
}
