package com.example.srt_app.utils

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.*
import androidx.datastore.preferences.preferencesDataStore
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ml.deployedOutputLanguage
import com.example.srt_app.ml.deployedSignLanguage
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import java.io.IOException

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

class SettingsManager(context: Context) {

    private val dataStore = context.applicationContext.dataStore

    object PreferencesKeys {
        val APP_LANGUAGE = stringPreferencesKey("app_language")
        val SIGN_LANGUAGE_STANDARD = stringPreferencesKey("sign_language_standard")
        val OUTPUT_LANGUAGE = stringPreferencesKey("output_language")
        val SHOW_SKELETON = booleanPreferencesKey("show_skeleton")
        val CONFIDENCE_THRESHOLD = floatPreferencesKey("confidence_threshold")
        val AUTO_FOCUS = booleanPreferencesKey("auto_focus")
        val TEXT_SIZE = stringPreferencesKey("text_size")
        val DISPLAY_DURATION = stringPreferencesKey("display_duration")
        val FLASH_ON_TRANSLATION = booleanPreferencesKey("flash_on_translation")
        val VIBRATION = booleanPreferencesKey("vibration")

        // Auth State (Minimal)
        val IS_LOGGED_IN = booleanPreferencesKey("is_logged_in")
        val SAVED_USERNAME = stringPreferencesKey("saved_username")
    }

    val settingsFlow: Flow<LocalPreferences> = dataStore.data
        .catch { exception ->
            if (exception is IOException) {
                emit(emptyPreferences())
            } else {
                throw exception
            }
        }.map { preferences ->
            LocalPreferences(
                appLanguage = normalizeAppLanguage(preferences[PreferencesKeys.APP_LANGUAGE]),
                signLanguageStandard = deployedSignLanguage(
                    preferences[PreferencesKeys.SIGN_LANGUAGE_STANDARD],
                ),
                outputLanguage = deployedOutputLanguage(
                    preferences[PreferencesKeys.OUTPUT_LANGUAGE],
                ),
                showSkeleton = preferences[PreferencesKeys.SHOW_SKELETON] ?: true,
                confidenceThreshold = preferences[PreferencesKeys.CONFIDENCE_THRESHOLD] ?: 0.5f,
                autoFocus = preferences[PreferencesKeys.AUTO_FOCUS] ?: true,
                textSize = preferences[PreferencesKeys.TEXT_SIZE] ?: "AA",
                displayDuration = preferences[PreferencesKeys.DISPLAY_DURATION] ?: "5s",
                flashOnTranslation = preferences[PreferencesKeys.FLASH_ON_TRANSLATION] ?: false,
                vibration = preferences[PreferencesKeys.VIBRATION] ?: true,
                isLoggedIn = preferences[PreferencesKeys.IS_LOGGED_IN] ?: false,
                savedUsername = preferences[PreferencesKeys.SAVED_USERNAME] ?: ""
            )
        }

    suspend fun setLoggedIn(loggedIn: Boolean, username: String = "") {
        dataStore.edit {
            it[PreferencesKeys.IS_LOGGED_IN] = loggedIn
            if (username.isNotEmpty()) {
                it[PreferencesKeys.SAVED_USERNAME] = username
            }
        }
    }

    suspend fun logout() {
        dataStore.edit {
            it[PreferencesKeys.IS_LOGGED_IN] = false
            it[PreferencesKeys.SAVED_USERNAME] = ""
        }
    }

    /** Atomically persist all user preference fields in a single DataStore transaction. */
    suspend fun updatePreferences(updated: UserSettings) {
        dataStore.edit { prefs ->
            prefs[PreferencesKeys.APP_LANGUAGE] = normalizeAppLanguage(updated.appLanguage)
            prefs[PreferencesKeys.SIGN_LANGUAGE_STANDARD] = DEPLOYED_SIGN_LANGUAGE
            prefs[PreferencesKeys.OUTPUT_LANGUAGE] = DEPLOYED_OUTPUT_LANGUAGE
            prefs[PreferencesKeys.SHOW_SKELETON] = updated.showSkeleton
            prefs[PreferencesKeys.CONFIDENCE_THRESHOLD] = updated.confidenceThreshold
            prefs[PreferencesKeys.AUTO_FOCUS] = updated.autoFocus
            prefs[PreferencesKeys.TEXT_SIZE] = updated.textSize
            prefs[PreferencesKeys.DISPLAY_DURATION] = updated.displayDuration
            prefs[PreferencesKeys.FLASH_ON_TRANSLATION] = updated.flashOnTranslation
            prefs[PreferencesKeys.VIBRATION] = updated.vibration
        }
    }

    suspend fun updateAppLanguage(language: String) {
        dataStore.edit { it[PreferencesKeys.APP_LANGUAGE] = normalizeAppLanguage(language) }
    }

    suspend fun updateSignLanguageStandard(@Suppress("UNUSED_PARAMETER") standard: String) {
        dataStore.edit { it[PreferencesKeys.SIGN_LANGUAGE_STANDARD] = DEPLOYED_SIGN_LANGUAGE }
    }

    suspend fun updateOutputLanguage(@Suppress("UNUSED_PARAMETER") language: String) {
        dataStore.edit { it[PreferencesKeys.OUTPUT_LANGUAGE] = DEPLOYED_OUTPUT_LANGUAGE }
    }

    suspend fun updateShowSkeleton(show: Boolean) {
        dataStore.edit { it[PreferencesKeys.SHOW_SKELETON] = show }
    }

    suspend fun updateConfidenceThreshold(threshold: Float) {
        dataStore.edit { it[PreferencesKeys.CONFIDENCE_THRESHOLD] = threshold }
    }

    suspend fun updateAutoFocus(enabled: Boolean) {
        dataStore.edit { it[PreferencesKeys.AUTO_FOCUS] = enabled }
    }

    suspend fun updateTextSize(size: String) {
        dataStore.edit { it[PreferencesKeys.TEXT_SIZE] = size }
    }

    suspend fun updateDisplayDuration(duration: String) {
        dataStore.edit { it[PreferencesKeys.DISPLAY_DURATION] = duration }
    }

    suspend fun updateFlashOnTranslation(enabled: Boolean) {
        dataStore.edit { it[PreferencesKeys.FLASH_ON_TRANSLATION] = enabled }
    }

    suspend fun updateVibration(enabled: Boolean) {
        dataStore.edit { it[PreferencesKeys.VIBRATION] = enabled }
    }

    /** Reset only user preference keys while preserving active login session state. */
    suspend fun resetSettings() {
        dataStore.edit { prefs ->
            prefs.remove(PreferencesKeys.APP_LANGUAGE)
            prefs.remove(PreferencesKeys.SIGN_LANGUAGE_STANDARD)
            prefs.remove(PreferencesKeys.OUTPUT_LANGUAGE)
            prefs.remove(PreferencesKeys.SHOW_SKELETON)
            prefs.remove(PreferencesKeys.CONFIDENCE_THRESHOLD)
            prefs.remove(PreferencesKeys.AUTO_FOCUS)
            prefs.remove(PreferencesKeys.TEXT_SIZE)
            prefs.remove(PreferencesKeys.DISPLAY_DURATION)
            prefs.remove(PreferencesKeys.FLASH_ON_TRANSLATION)
            prefs.remove(PreferencesKeys.VIBRATION)
        }
    }

    private companion object {
        fun normalizeAppLanguage(language: String?): String = when (language?.lowercase()) {
            "en" -> "en"
            else -> "zh"
        }
    }
}

/**
 * 仅包含本地偏好设置与基本的登录状态位
 */
data class LocalPreferences(
    val appLanguage: String,
    val signLanguageStandard: String,
    val outputLanguage: String,
    val showSkeleton: Boolean,
    val confidenceThreshold: Float,
    val autoFocus: Boolean,
    val textSize: String,
    val displayDuration: String,
    val flashOnTranslation: Boolean,
    val vibration: Boolean,
    val isLoggedIn: Boolean,
    val savedUsername: String
)
