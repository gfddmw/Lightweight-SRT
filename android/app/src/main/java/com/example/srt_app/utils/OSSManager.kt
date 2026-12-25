package com.example.srt_app.utils

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Log
import com.alibaba.sdk.android.oss.ClientConfiguration
import com.alibaba.sdk.android.oss.OSSClient
import com.alibaba.sdk.android.oss.common.auth.OSSStsTokenCredentialProvider
import com.alibaba.sdk.android.oss.model.PutObjectRequest
import com.example.srt_app.BuildConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.util.UUID

/**
 * 阿里云 OSS 头像上传管理器。
 * 强制使用后端下发的 STS 临时凭证，并在上传前按最大尺寸采样压缩图片以避免 OOM。
 */
class OSSManager(
    context: Context,
    private val stsTokenProvider: suspend () -> Result<Map<String, String>>,
    private val bucketName: String = BuildConfig.SRT_OSS_BUCKET,
    private val endpoint: String = BuildConfig.SRT_OSS_ENDPOINT,
) {
    private val appContext = context.applicationContext

    suspend fun uploadImage(uri: Uri): Result<String> = withContext(Dispatchers.IO) {
        val cleanBucket = bucketName.trim()
        val cleanEndpoint = endpoint.trim().removePrefix("https://").removePrefix("http://").trimEnd('/')
        if (cleanBucket.isEmpty() || cleanEndpoint.isEmpty()) {
            return@withContext Result.failure(
                IllegalStateException("当前离线构建未配置云端 OSS 上传服务"),
            )
        }
        try {
            val stsResult = stsTokenProvider()
            val creds = stsResult.getOrElse { error ->
                return@withContext Result.failure(
                    IllegalStateException("无法获取临时上传凭证，请先在服务端配置 STS：${error.message ?: "unknown"}", error),
                )
            }
            val accessKeyId = (creds["AccessKeyId"] ?: creds["accessKeyId"] ?: creds["access_key_id"]).orEmpty().trim()
            val accessKeySecret = (creds["AccessKeySecret"] ?: creds["accessKeySecret"] ?: creds["access_key_secret"]).orEmpty().trim()
            val securityToken = (creds["SecurityToken"] ?: creds["securityToken"] ?: creds["security_token"]).orEmpty().trim()
            if (accessKeyId.isEmpty() || accessKeySecret.isEmpty() || securityToken.isEmpty()) {
                return@withContext Result.failure(IllegalStateException("服务端返回的 OSS STS 临时凭证不完整"))
            }

            val compressedBytes = decodeAndCompressAvatar(uri)
                ?: return@withContext Result.failure(IllegalArgumentException("所选图片无效或无法读取"))

            val fileName = "avatars/${UUID.randomUUID()}.jpg"
            val credentialProvider = OSSStsTokenCredentialProvider(accessKeyId, accessKeySecret, securityToken)
            val conf = ClientConfiguration().apply {
                connectionTimeout = 15 * 1000
                socketTimeout = 15 * 1000
                maxErrorRetry = 2
            }
            val oss = OSSClient(appContext, "https://$cleanEndpoint", credentialProvider, conf)
            val put = PutObjectRequest(cleanBucket, fileName, compressedBytes)
            oss.putObject(put)

            val url = "https://$cleanBucket.$cleanEndpoint/$fileName"
            Log.i(TAG, "Avatar uploaded successfully: bytes=${compressedBytes.size}")
            Result.success(url)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Avatar upload failed: ${e.javaClass.simpleName}")
            Result.failure(e)
        }
    }

    private fun decodeAndCompressAvatar(uri: Uri): ByteArray? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        appContext.contentResolver.openInputStream(uri)?.use { input ->
            BitmapFactory.decodeStream(input, null, bounds)
        } ?: return null

        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        val decodeOptions = BitmapFactory.Options().apply {
            inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, MAX_AVATAR_DIMENSION)
            inPreferredConfig = Bitmap.Config.RGB_565
        }
        val sampledBitmap = appContext.contentResolver.openInputStream(uri)?.use { input ->
            BitmapFactory.decodeStream(input, null, decodeOptions)
        } ?: return null

        val scaledBitmap = scaleDownIfNeeded(sampledBitmap, MAX_AVATAR_DIMENSION)
        return try {
            ByteArrayOutputStream().use { out ->
                scaledBitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                out.toByteArray()
            }
        } finally {
            if (scaledBitmap !== sampledBitmap) scaledBitmap.recycle()
            sampledBitmap.recycle()
        }
    }

    private fun calculateInSampleSize(width: Int, height: Int, maxDim: Int): Int {
        var inSampleSize = 1
        while (width / (inSampleSize * 2) >= maxDim || height / (inSampleSize * 2) >= maxDim) {
            inSampleSize *= 2
        }
        return inSampleSize
    }

    private fun scaleDownIfNeeded(bitmap: Bitmap, maxDim: Int): Bitmap {
        val maxSide = maxOf(bitmap.width, bitmap.height)
        if (maxSide <= maxDim) return bitmap
        val ratio = maxDim.toFloat() / maxSide.toFloat()
        val targetW = (bitmap.width * ratio).toInt().coerceAtLeast(1)
        val targetH = (bitmap.height * ratio).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
    }

    private companion object {
        const val TAG = "OSSManager"
        const val MAX_AVATAR_DIMENSION = 512
        const val JPEG_QUALITY = 82
    }
}
