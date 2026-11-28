package com.example.srt_app.ml

import com.google.gson.JsonParser
import java.io.File
import org.junit.Assert.*
import org.junit.Test

class CriticalSentenceGuardTest {
    @Test fun `invented shared contracts are enforced`() {
        val fixture = generateSequence(File(requireNotNull(System.getProperty("user.dir")))) { it.parentFile }
            .map { File(it, "data/contracts/sentence-critical-cases.json") }
            .first { it.isFile }
        val cases = JsonParser.parseString(fixture.readText()).asJsonObject["cases"].asJsonArray
        for (row in cases) {
            val case = row.asJsonObject
            val alternatives = case["alternatives"]?.asJsonArray?.map {
                it.asJsonArray[0].asString to it.asJsonArray[1].asFloat
            } ?: emptyList()
            val expected = case["expected"].takeUnless { it.isJsonNull }?.asString
            assertEquals(case["id"].asString, expected,
                CriticalSentenceGuard.validate(case["gloss"].asString, case["sentence"].asString, alternatives)?.name)
        }
    }

    @Test fun `compound Chinese numbers preserve age and quantities`() {
        assertNull(CriticalSentenceGuard.validate("我们 二百零三 人", "咱们有203人。"))
        assertNotNull(CriticalSentenceGuard.validate("我们 二百零三 人", "咱们有230人。"))
        assertNull(CriticalSentenceGuard.validate("我 三点五 元", "我有3.50元。"))
    }

    @Test fun `non numeric words and invalid alternative scores do not cause rejection`() {
        assertNull(CriticalSentenceGuard.validate("我 去", "我不得不去。"))
        assertNull(CriticalSentenceGuard.validate("我 四 岁", "我四岁。", listOf("我五岁" to Float.NaN)))
        assertNull(CriticalSentenceGuard.validate("风景 漂亮", "风景不错。"))
    }

    @Test fun `negation aspect remains distinct`() {
        assertNull(CriticalSentenceGuard.validate("一直 不 上网", "从不上网。"))
        assertEquals(CriticalGuardFailure.ChangedCriticalMeaning,
            CriticalSentenceGuard.validate("还 没有 去", "不去。"))
    }

    @Test fun `clear roles bind actor predicate and object`() {
        assertEquals(listOf("first_singular|like|second_singular"),
            CriticalSentenceGuard.extractCriticalFacts("我很喜欢你。") ["roles"])
        assertEquals(listOf("second_singular|help|first_singular"),
            CriticalSentenceGuard.extractCriticalFacts("您一直帮助我。") ["roles"])
        assertEquals(listOf("first_singular|hate|second_singular"),
            CriticalSentenceGuard.extractCriticalFacts("我非常厌恶你。") ["roles"])
    }

    @Test fun `unclear roles are unknown rather than inferred`() {
        for (text in listOf("你 我 喜欢", "我被你喜欢", "小王喜欢你", "我喜欢你的书", "我希望你帮助我")) {
            assertEquals(text, emptyList<String>(), CriticalSentenceGuard.extractCriticalFacts(text)["roles"])
        }
    }
}
