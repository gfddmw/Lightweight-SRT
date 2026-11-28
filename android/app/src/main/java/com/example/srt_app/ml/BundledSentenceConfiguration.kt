package com.example.srt_app.ml

import com.google.gson.JsonParser

/** Optional private-install defaults. Saved user settings, including a cleared key, always win. */
internal object BundledSentenceConfiguration {
    const val ASSET_NAME = "sentence_translation_bootstrap.json"

    fun resolve(saved: SentenceTranslationConfig?, bundledJson: String?): SentenceTranslationConfig {
        if (saved != null) return saved
        val bundled = runCatching {
            val json = JsonParser.parseString(bundledJson ?: return@runCatching null).asJsonObject
            if (json.get("schema_version")?.asInt != 1) return@runCatching null
            SentenceTranslationConfig(
                endpoint = json.get("endpoint").asString.trim(),
                model = json.get("model").asString.trim(),
                apiKey = json.get("api_key").asString.trim(),
            ).takeIf { it.validationFailure() == null }
        }.getOrNull()
        return bundled ?: SentenceTranslationConfig()
    }
}
