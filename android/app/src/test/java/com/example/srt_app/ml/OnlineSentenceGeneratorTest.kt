package com.example.srt_app.ml

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.*
import org.junit.Test
import java.io.IOException
import java.net.SocketTimeoutException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Application interceptors provide local responses; none of these tests contact a provider. */
class OnlineSentenceGeneratorTest {
    @Test fun `client authenticates and reconstructs an actual request without a network call`() = runBlocking {
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            assertEquals("Bearer test-key", chain.request().header("Authorization"))
            assertEquals("POST", chain.request().method)
            response(chain, 200,
                """{"choices":[{"finish_reason":"stop","message":{"content":"我明天去学校。"}}]}""")
        }.build()
        val generator = OnlineSentenceGenerator({ SentenceTranslationConfig(apiKey = "test-key") }, client)
        assertEquals("我明天去学校。", generator.generate("我 明天 学校 去", emptyList()))
        client.dispatcher.executorService.shutdown()
    }

    @Test fun `provider and transport errors retain actionable categories`() = runBlocking {
        for ((code, failure) in listOf(401 to SentenceFailure.Authentication, 429 to SentenceFailure.RateLimited,
            503 to SentenceFailure.Server, 200 to SentenceFailure.InvalidResponse)) {
            val client = OkHttpClient.Builder().addInterceptor { response(it, code, "{}") }.build()
            expectFailure(failure) {
                OnlineSentenceGenerator({ SentenceTranslationConfig(apiKey = "test-key") }, client)
                    .generate("你好", emptyList())
            }
            client.dispatcher.executorService.shutdown()
        }
        for ((error, failure) in listOf(IOException("no network") to SentenceFailure.Network,
            SocketTimeoutException("timeout") to SentenceFailure.Timeout)) {
            val client = OkHttpClient.Builder().retryOnConnectionFailure(false).addInterceptor { throw error }.build()
            expectFailure(failure) {
                OnlineSentenceGenerator({ SentenceTranslationConfig(apiKey = "test-key") }, client)
                    .generate("你好", emptyList())
            }
            client.dispatcher.executorService.shutdown()
        }
    }

    @Test fun `unconfigured generation never sends a request`() = runBlocking {
        val client = OkHttpClient.Builder().addInterceptor { fail("Must not call provider"); response(it, 200, "{}") }.build()
        expectFailure(SentenceFailure.NotConfigured) {
            OnlineSentenceGenerator({ SentenceTranslationConfig() }, client).generate("你好", emptyList())
        }
    }

    @Test fun `cancelling generation cancels the underlying OkHttp call`() = runBlocking {
        val started = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val client = OkHttpClient.Builder().addInterceptor {
            started.complete(Unit)
            release.await(3, TimeUnit.SECONDS)
            response(it, 200, "{}")
        }.build()
        try {
            val job = launch {
                OnlineSentenceGenerator({ SentenceTranslationConfig(apiKey = "test-key") }, client)
                    .generate("你好", emptyList())
            }
            withTimeout(2000) { started.await() }
            val call = client.dispatcher.runningCalls().single()
            job.cancelAndJoin()
            assertTrue(call.isCanceled())
        } finally {
            release.countDown()
            withContext(Dispatchers.IO) {
                client.dispatcher.executorService.shutdown()
                client.dispatcher.executorService.awaitTermination(3, TimeUnit.SECONDS)
            }
        }
    }

    private suspend fun expectFailure(expected: SentenceFailure, operation: suspend () -> Unit) {
        try { operation(); fail("Expected $expected") }
        catch (error: SentenceTranslationException) { assertEquals(expected, error.failure) }
    }

    private fun response(chain: Interceptor.Chain, code: Int, body: String): Response = Response.Builder()
        .request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("Local test")
        .body(body.toResponseBody("application/json".toMediaType())).build()
}
