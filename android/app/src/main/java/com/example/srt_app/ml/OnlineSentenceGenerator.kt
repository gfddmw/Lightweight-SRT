package com.example.srt_app.ml

import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.io.InterruptedIOException
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

fun interface SentenceGenerator {
    suspend fun generate(gloss: String, previousSentences: List<String>): String

    suspend fun generate(recognition: SentenceRecognition, previousSentences: List<String>): String =
        generate(recognition.gloss, previousSentences)
}

/** No image upload, request-body logging, or automatic paid retries. Cancellation closes the call. */
class OnlineSentenceGenerator(
    private val configuration: () -> SentenceTranslationConfig,
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(40, TimeUnit.SECONDS)
        .callTimeout(45, TimeUnit.SECONDS)
        .retryOnConnectionFailure(false)
        .followRedirects(false)
        .followSslRedirects(false)
        .build(),
) : SentenceGenerator {
    override suspend fun generate(gloss: String, previousSentences: List<String>): String {
        val config = configuration()
        config.validationFailure()?.let { throw SentenceTranslationException(it) }
        val request = Request.Builder()
            .url(config.endpoint.trim())
            .header("Authorization", "Bearer ${config.apiKey.trim()}")
            .header("Accept", "application/json")
            .post(SentenceTranslationProtocol.requestJson(gloss, previousSentences, config)
                .toRequestBody("application/json; charset=utf-8".toMediaType()))
            .build()
        val responseBody = suspendCancellableCoroutine<String> { continuation ->
            val call = client.newCall(request)
            continuation.invokeOnCancellation { call.cancel() }
            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (continuation.isActive) continuation.resumeWithException(
                        SentenceTranslationException(if (e is InterruptedIOException) SentenceFailure.Timeout else SentenceFailure.Network),
                    )
                }

                override fun onResponse(call: Call, response: Response) {
                    try {
                        val body = response.use {
                            if (!it.isSuccessful) throw SentenceTranslationException(when (it.code) {
                                401, 403 -> SentenceFailure.Authentication
                                429 -> SentenceFailure.RateLimited
                                else -> SentenceFailure.Server
                            })
                            val source = it.body?.source()
                                ?: throw SentenceTranslationException(SentenceFailure.InvalidResponse)
                            source.request(65_537)
                            if (source.buffer.size > 65_536) throw SentenceTranslationException(SentenceFailure.InvalidResponse)
                            source.readUtf8()
                        }
                        if (continuation.isActive) continuation.resume(body)
                    } catch (error: Exception) {
                        val failure = when (error) {
                            is SentenceTranslationException -> error
                            is InterruptedIOException -> SentenceTranslationException(SentenceFailure.Timeout)
                            else -> SentenceTranslationException(SentenceFailure.Network)
                        }
                        if (continuation.isActive) continuation.resumeWithException(failure)
                    }
                }
            })
        }
        return SentenceTranslationProtocol.parseResponse(responseBody)
    }
}
