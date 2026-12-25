package com.example.srt_app.utils

import android.util.Log
import com.example.srt_app.BuildConfig
import com.google.gson.Gson
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.util.concurrent.TimeUnit

/**
 * 阿里云专用网络客户端（安全日志、无硬编码网关与资源释放版）。
 * 默认从 BuildConfig 注入云端网关；纯离线构建中网关为空时自动短路，不产生外网请求。
 */
class AliCloudClient(
    private var baseUrl: String = BuildConfig.SRT_CLOUD_API_BASE_URL,
    @Volatile private var accessToken: String = ""
) {
    private val gson = Gson()
    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(15, TimeUnit.SECONDS)
        .callTimeout(30, TimeUnit.SECONDS)
        .followRedirects(false)
        .followSslRedirects(false)
        .build()

    fun updateToken(token: String) {
        this.accessToken = token
    }

    suspend fun <T> request(
        method: String,
        path: String,
        body: Any? = null,
        responseType: Class<T>
    ): T? = withContext(Dispatchers.IO) {
        val trimmedBase = baseUrl.trim().trimEnd('/')
        val url = when {
            path.startsWith("https://") -> path
            trimmedBase.startsWith("https://") -> "$trimmedBase$path"
            else -> {
                Log.i(TAG, "Cloud API baseUrl not configured; skipping network request")
                return@withContext null
            }
        }
        val normalizedMethod = method.uppercase()

        val requestBuilder = Request.Builder()
            .url(url)
            .addHeader("Accept", "application/json")
            .apply {
                val token = accessToken
                if (token.isNotEmpty()) {
                    addHeader("Authorization", "Bearer $token")
                }
            }

        when (normalizedMethod) {
            "POST", "PUT", "DELETE" -> {
                val jsonString = if (body != null) gson.toJson(body) else "{}"
                val jsonBody = jsonString.toRequestBody(JSON_MEDIA_TYPE)
                requestBuilder.addHeader("Content-Type", "application/json")
                when (normalizedMethod) {
                    "POST" -> requestBuilder.post(jsonBody)
                    "PUT" -> requestBuilder.put(jsonBody)
                    else -> requestBuilder.delete(jsonBody)
                }
            }
            else -> requestBuilder.get()
        }

        return@withContext try {
            client.newCall(requestBuilder.build()).execute().use { response ->
                val responseBody = response.body?.string()
                if (response.isSuccessful && responseBody != null) {
                    gson.fromJson(responseBody, responseType)
                } else {
                    Log.w(TAG, "HTTP request failed: method=$normalizedMethod code=${response.code}")
                    null
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "HTTP request exception: method=$normalizedMethod type=${e.javaClass.simpleName}")
            null
        }
    }

    private companion object {
        const val TAG = "AliCloudClient"
        val JSON_MEDIA_TYPE = "application/json".toMediaType()
    }
}
