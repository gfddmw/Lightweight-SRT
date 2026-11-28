package com.example.srt_app.utils

import android.content.Context
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ml.BundledSentenceConfiguration
import com.example.srt_app.ml.SentenceGenerationMode

/** Separate from account tokens; never synchronized to the account service. */
class SentenceTranslationSettings(context: Context) {
    private val assets = context.applicationContext.assets
    private val preferences = EncryptedSharedPreferences.create(
        context.applicationContext,
        "sentence_translation_secure",
        MasterKey.Builder(context.applicationContext).setKeyScheme(MasterKey.KeyScheme.AES256_GCM).build(),
        EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
        EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
    )

    fun load(): SentenceTranslationConfig {
        val defaults = SentenceTranslationConfig()
        val saved = if (preferences.contains("api_key")) SentenceTranslationConfig(
            endpoint = preferences.getString("endpoint", defaults.endpoint) ?: defaults.endpoint,
            model = preferences.getString("model", defaults.model) ?: defaults.model,
            apiKey = preferences.getString("api_key", "").orEmpty(),
        ) else null
        val bundledJson = if (saved == null) runCatching {
            assets.open(BundledSentenceConfiguration.ASSET_NAME)
                .bufferedReader(Charsets.UTF_8).use { it.readText() }
        }.getOrNull() else null
        val resolved = BundledSentenceConfiguration.resolve(saved, bundledJson)
        if (saved == null && resolved.validationFailure() == null) save(resolved)
        return resolved
    }

    fun save(config: SentenceTranslationConfig) {
        preferences.edit()
            .putString("endpoint", config.endpoint.trim())
            .putString("model", config.model.trim())
            .putString("api_key", config.apiKey.trim())
            .apply()
    }

    fun loadMode(): SentenceGenerationMode = if (preferences.getString("generation_mode", "offline") == "online") {
        SentenceGenerationMode.Online
    } else SentenceGenerationMode.Offline

    fun saveMode(mode: SentenceGenerationMode) {
        preferences.edit().putString("generation_mode", if (mode == SentenceGenerationMode.Online) "online" else "offline").apply()
    }
}
