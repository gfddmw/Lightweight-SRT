package com.example.srt_app.data

import android.content.Context
import android.util.Log
import com.example.srt_app.BuildConfig
import com.example.srt_app.utils.AliCloudClient
import com.example.srt_app.utils.SettingsManager
import com.example.srt_app.utils.TokenManager
import com.google.gson.annotations.SerializedName
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import java.net.URLEncoder

class UserRepository(
    context: Context,
    @Suppress("UNUSED_PARAMETER") userDao: UserDao,
    private val settingsManager: SettingsManager,
    private val tokenManager: TokenManager
) {
    @Suppress("unused")
    private val appContext = context.applicationContext
    private val aliClient = AliCloudClient()

    private val _userProfile = MutableStateFlow(UserProfile())
    val userProfile: StateFlow<UserProfile> = _userProfile.asStateFlow()

    private fun encodeQueryValue(value: String): String =
        URLEncoder.encode(value, Charsets.UTF_8.name())

    /**
     * 实现阿里云登录逻辑
     */
    suspend fun login(email: String, password: String): Result<AuthData> = withContext(Dispatchers.IO) {
        try {
            val loginData = mapOf("username" to email, "password" to password)
            val response = aliClient.request(
                method = "POST",
                path = "/login",
                body = loginData,
                responseType = AuthData::class.java
            )

            if (response != null) {
                tokenManager.saveTokens(response.accessToken, response.refreshToken)
                aliClient.updateToken(response.accessToken)
                settingsManager.setLoggedIn(true, response.user.username)
                fetchUserProfile(response.user.username)
                Result.success(response)
            } else {
                Result.failure(Exception("Login failed on AliCloud"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * 从云端拉取最新的用户信息
     */
    suspend fun fetchUserProfile(username: String = ""): Result<UserProfile> = withContext(Dispatchers.IO) {
        try {
            var targetUsername = username
            if (targetUsername.isEmpty()) {
                val prefs = settingsManager.settingsFlow.first()
                targetUsername = prefs.savedUsername
            }

            if (targetUsername.isEmpty() || targetUsername == "Guest") {
                return@withContext Result.failure(Exception("No user logged in"))
            }

            val response = aliClient.request(
                method = "GET",
                path = "/get_profile?username=${encodeQueryValue(targetUsername)}",
                responseType = Map::class.java
            )

            if (response != null && (response["status"] == "success" || response["statusCode"] == 200.0)) {
                val profileMap = response["profile"] as? Map<*, *>
                val newProfile = UserProfile(
                    nickname = profileMap?.get("nickname") as? String ?: targetUsername,
                    description = profileMap?.get("description") as? String ?: "Offline User",
                    avatarUrl = profileMap?.get("avatarUrl") as? String ?: ""
                )
                _userProfile.value = newProfile
                Result.success(newProfile)
            } else {
                Result.failure(Exception("Profile not found on cloud"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Fetch profile error: ${e.javaClass.simpleName}")
            Result.failure(e)
        }
    }

    val isCloudAccountEnabled: Boolean
        get() = BuildConfig.SRT_CLOUD_ACCOUNT_ENABLED && BuildConfig.SRT_CLOUD_API_BASE_URL.isNotBlank()

    suspend fun performStartupSync() {
        if (!isCloudAccountEnabled) return
        val token = tokenManager.getAccessToken()
        if (token.isNotEmpty()) {
            aliClient.updateToken(token)
            fetchUserProfile()
        }
    }

    /**
     * 发送验证码 (阿里云适配)
     */
    suspend fun sendVerificationCode(email: String): Result<String> = withContext(Dispatchers.IO) {
        try {
            val response = aliClient.request(
                method = "POST",
                path = "/send_code",
                body = mapOf("email" to email),
                responseType = Map::class.java
            )
            val id = response?.get("verification_id") as? String ?: ""
            if (id.isNotEmpty()) Result.success(id) else Result.failure(Exception("Send failed"))
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * 验证码登录 (阿里云适配)
     */
    suspend fun loginWithCode(email: String, code: String, id: String): Result<AuthData> = withContext(Dispatchers.IO) {
        try {
            val response = aliClient.request(
                method = "POST",
                path = "/login_with_code",
                body = mapOf("email" to email, "code" to code, "verification_id" to id),
                responseType = AuthData::class.java
            )
            if (response != null) {
                tokenManager.saveTokens(response.accessToken, response.refreshToken)
                aliClient.updateToken(response.accessToken)
                settingsManager.setLoggedIn(true, response.user.username)
                fetchUserProfile(response.user.username)
                Result.success(response)
            } else {
                Result.failure(Exception("Login failed"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * 注册 (阿里云适配)
     */
    suspend fun register(user: User, code: String, id: String): Result<AuthData> = withContext(Dispatchers.IO) {
        try {
            val response = aliClient.request(
                method = "POST",
                path = "/register",
                body = mapOf(
                    "username" to user.username,
                    "password" to user.password,
                    "email" to user.email,
                    "code" to code,
                    "verification_id" to id
                ),
                responseType = AuthData::class.java
            )
            if (response != null) {
                tokenManager.saveTokens(response.accessToken, response.refreshToken)
                aliClient.updateToken(response.accessToken)
                settingsManager.setLoggedIn(true, response.user.username)
                _userProfile.value = UserProfile(nickname = response.user.username)
                Result.success(response)
            } else {
                Result.failure(Exception("Register failed"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * 修改阿里云上的用户信息
     */
    suspend fun updateUserProfile(nickname: String, description: String, avatarUrl: String = ""): Result<Unit> = withContext(Dispatchers.IO) {
        try {
            val prefs = settingsManager.settingsFlow.first()
            val currentUsername = prefs.savedUsername
            if (currentUsername.isEmpty()) {
                return@withContext Result.failure(Exception("No user logged in"))
            }

            val updateData = mutableMapOf(
                "username" to currentUsername,
                "nickname" to nickname,
                "description" to description
            )
            if (avatarUrl.isNotEmpty()) {
                updateData["avatarUrl"] = avatarUrl
            }

            val response = aliClient.request(
                method = "POST",
                path = "/update_profile?username=${encodeQueryValue(currentUsername)}",
                body = updateData,
                responseType = Map::class.java
            )

            if (response != null && (response["status"] == "success" || response["statusCode"] == 200.0)) {
                _userProfile.value = _userProfile.value.copy(
                    nickname = nickname,
                    description = description,
                    avatarUrl = if (avatarUrl.isNotEmpty()) avatarUrl else _userProfile.value.avatarUrl
                )
                Result.success(Unit)
            } else {
                Result.failure(Exception("Update failed"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun logout() {
        tokenManager.clear()
        aliClient.updateToken("")
        settingsManager.logout()
        _userProfile.value = UserProfile()
    }

    /**
     * 获取 OSS 上传所需的 STS 临时凭证
     */
    suspend fun fetchSTSToken(): Result<Map<String, String>> = withContext(Dispatchers.IO) {
        try {
            val response = aliClient.request(
                method = "GET",
                path = "/get_sts_token",
                responseType = Map::class.java
            )
            if (response != null) {
                val safeMap = response.entries.associate { (k, v) ->
                    k.toString() to (v?.toString() ?: "")
                }
                Result.success(safeMap)
            } else {
                Result.failure(Exception("Failed to get STS token"))
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private companion object {
        const val TAG = "UserRepository"
    }
}

data class UserProfile(
    val nickname: String = "Guest",
    val description: String = "Offline User",
    val avatarUrl: String = "",
    val totalTranslations: Int = 0,
    val accuracy: Float = 0.0f,
    val expertLevel: Int = 0
)

data class AuthData(
    @SerializedName("user") val user: User,
    @SerializedName("access_token") val accessToken: String,
    @SerializedName("refresh_token") val refreshToken: String
)
