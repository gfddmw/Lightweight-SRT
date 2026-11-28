package com.example.srt_app.ml

import java.math.BigDecimal
import java.math.BigInteger

enum class CriticalGuardFailure { AmbiguousRecognition, ChangedCriticalMeaning }

/**
 * Lexical guard, not a semantic parser or proof of correctness.
 *
 * Protects common explicit numeric forms, personal pronouns (third-person gender
 * is equivalent), listed relative times, and listed negation/aspect scopes.
 * A closed rule also binds single-clause pronoun-verb-pronoun roles for only
 * 喜欢/喜爱, 帮助/帮, and 讨厌/厌恶 with listed modifiers, when both sides parse clearly.
 * Unknown roles do not establish a conflict; two pronouns before a gloss verb
 * never imply subject/object order. No general Chinese or CSL parsing is claimed.
 * It does not resolve names/coreference, implicit subjects, units, fact-to-person
 * bindings, other predicates, passive/embedded clauses, or arbitrary paraphrases.
 * Sets ignore repeats.
 * Both missed changes and false rejections remain possible; report Dev rejection
 * coverage separately and score abstentions as failures. No Test-derived rules.
 *
 * Shared invented cases: data/contracts/sentence-critical-cases.json.
 * Keep normalization aligned with Python evaluation/sentence_semantics.py.
 */
object CriticalSentenceGuard {
    // Relative weights among returned hypotheses, NOT calibrated correctness.
    // Initial policy; any calibration must use Dev and be frozen before Test.
    const val AMBIGUITY_WEIGHT_RATIO = 0.80
    private val digits = "零〇一二两三四五六七八九".toList().zip(listOf(0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)).toMap()
    private val numeral = Regex("[负-]?[0-9零〇一二两三四五六七八九十百千万亿]+(?:[.点][0-9零〇一二两三四五六七八九]+)?")
    private val nonNumeric = Regex("一直|一定|一起|一样|一边|一般|一旦|一切|一向|一下|一会儿?|一点儿?(?![0-9零〇一二两三四五六七八九])|(?<![0-9零〇一二两三四五六七八九十百千万亿])(?:万一|千万(?=[别不]))|看一看|试一试|想一想")
    private val unit = Regex("^(?:岁|年|月|日|天|小时|分钟|秒|点|元|块|角|分|米|公里|厘米|斤|公斤|克|度|个|人|本|只|条|张|件|辆|杯|瓶|次|遍|支|首|朵|片|棵|束|套|双|把|间|座|台|门|袋|盘|碗|顿|幅|封|页|册|架|头|匹|所|位|名|百|千|万|亿)")
    private val pronouns = linkedMapOf(
        "我们" to "first_plural", "咱们" to "first_plural", "我" to "first_singular", "本人" to "first_singular",
        "你们" to "second_plural", "您们" to "second_plural", "你" to "second_singular", "您" to "second_singular",
        "他们" to "third_plural", "她们" to "third_plural", "它们" to "third_plural",
        "他" to "third_singular", "她" to "third_singular", "它" to "third_singular"
    )
    private val times = linkedMapOf(
        "大前天" to "three_days_ago", "大后天" to "in_three_days", "前天" to "day_before_yesterday", "后天" to "day_after_tomorrow",
        "今天" to "today", "今日" to "today", "昨天" to "yesterday", "昨日" to "yesterday", "明天" to "tomorrow", "明日" to "tomorrow",
        "今年" to "this_year", "本年" to "this_year", "去年" to "last_year", "明年" to "next_year", "前年" to "year_before_last", "后年" to "year_after_next",
        "现在" to "now", "此刻" to "now", "目前" to "now", "刚才" to "just_now", "刚刚" to "just_now",
        "早上" to "morning", "早晨" to "morning", "上午" to "morning", "中午" to "noon",
        "下午" to "afternoon", "晚上" to "evening", "夜晚" to "evening", "今晚" to "tonight", "今夜" to "tonight", "今天晚上" to "tonight", "今日晚上" to "tonight",
        "上周" to "last_week", "上星期" to "last_week", "本周" to "this_week", "这周" to "this_week", "这星期" to "this_week",
        "下周" to "next_week", "下星期" to "next_week", "上个月" to "last_month", "这个月" to "this_month", "本月" to "this_month", "下个月" to "next_month"
    )
    private fun aliases(values: Map<String, String>) = Regex(values.keys.sortedByDescending { it.length }.joinToString("|"))
    private val personPattern = aliases(pronouns)
    private val roleVerbs = linkedMapOf("喜欢" to "like", "喜爱" to "like", "帮助" to "help", "帮" to "help",
        "讨厌" to "hate", "厌恶" to "hate")
    private val roleModifiers = "非常|真的|特别|一直|总是|从来|已经|可以|没有|不再|并|根本|还|也|都|很|真|会|能|不|没|只"
    // Require a full simple clause, avoiding guesses in possessives, names,
    // passive/embedded/multiple clauses and object-before-subject gloss orders.
    private val rolePattern = Regex(
        "(${personPattern.pattern})(?:$roleModifiers)*(${aliases(roleVerbs).pattern})" +
            "(?:了|过|着)?(${personPattern.pattern})(?:了|啊|呀|呢|吧)?[。！？.!?]?"
    )
    private val timePattern = aliases(times)
    private val negationExceptions = Regex("不得不|不能不|不仅|不但|不错|不得了|不得已|不管|不论|不约而同|不久|不然|不知不觉|没关系|没问题|没错|差不多|特别|别人|别的|别处|别致|告别|区别|分别|个别|性别|未来")
    private val negationScopes = listOf(
        "not_always" to Regex("(?:不(?:能|可以|可|是|会)?|没(?:有)?)(?:一直|总是|总|永远)"),
        "never" to Regex("(?:一直|总是|总|永远)(?:不(?:能|可)?|没(?:有)?)|从(?:来)?(?:不|没(?:有)?)|未曾|不曾"),
        "not_yet" to Regex("(?:还|尚)(?:未|没(?:有)?)"),
        "not_necessarily" to Regex("不一定|未必"),
        "not_all" to Regex("不(?:完全|全|都)|并非所有"),
        "no_longer" to Regex("不再|再也不"),
        "no_need" to Regex("不必|不用|无需|没(?:有)?必要|不需要"),
        "negative" to Regex("不(?:能|要|可|是|会)?|没(?:有)?|未|别|禁止|不得|非(?=法)")
    )

    fun validate(
        gloss: String,
        sentence: String,
        alternatives: List<Pair<String, Float>> = emptyList()
    ): CriticalGuardFailure? {
        val source = extractCriticalFacts(gloss, gloss = true)
        val valid = alternatives.take(3).filter { it.second.isFinite() && it.second > 0f }
        val bestWeight = valid.maxOfOrNull { it.second }
        if (bestWeight != null && valid.any {
                it.second.toDouble() / bestWeight.toDouble() >= AMBIGUITY_WEIGHT_RATIO &&
                    criticalDifference(extractCriticalFacts(it.first, gloss = true), source)
            }) return CriticalGuardFailure.AmbiguousRecognition
        val output = extractCriticalFacts(sentence).toMutableMap()
        // Article-like 一 before a classifier is allowed only when source has no
        // number. Measured quantities (一岁/一天/一元) and Arabic 1 stay protected.
        if (source["numbers"].isNullOrEmpty() && output["numbers"] == listOf("1")) {
            val reduced = sentence.replace(Regex("一(?=[个本只条张件辆杯瓶所位名支首朵片棵束套双把间座台门袋盘碗顿幅封页册架头匹])"), "")
            if (extractCriticalFacts(reduced)["numbers"].isNullOrEmpty()) output["numbers"] = emptyList()
        }
        return if (criticalDifference(source, output)) CriticalGuardFailure.ChangedCriticalMeaning else null
    }

    private fun criticalDifference(left: Map<String, List<String>>, right: Map<String, List<String>>): Boolean =
        left.keys.filter { it != "roles" }.any { left[it] != right[it] } ||
            (!left["roles"].isNullOrEmpty() && !right["roles"].isNullOrEmpty() && left["roles"] != right["roles"])

    /** Exposed internally for parity tests; values are sorted unique lexical facts. */
    internal fun extractCriticalFacts(text: String, gloss: Boolean = false): Map<String, List<String>> {
        var compact = text.replace(Regex("\\s+"), "")
        if (gloss) compact = compact.replace("今天年龄", "今年年龄")
        val numericText = nonNumeric.replace(compact, "·")
        val standalone = if (gloss) text.split(Regex("\\s+")).filter { numeral.matches(it) }.toSet() else emptySet()
        val numbers = mutableSetOf<String>()
        for (match in numeral.findAll(numericText)) {
            val token = match.value
            if (token.length == 1 && digits.containsKey(token[0]) &&
                !unit.containsMatchIn(numericText.substring(match.range.last + 1)) &&
                !Regex("^[。！？，、；：.!?,;:]?$").matches(numericText.substring(match.range.last + 1)) &&
                !(match.range.first > 0 && numericText[match.range.first - 1] == '第') && token !in standalone) continue
            number(token)?.let { numbers.add(it) }
        }
        val personText = compact.replace("其他", "其·").replace("吉他", "吉·")
        val people = personPattern.findAll(personText).map { pronouns.getValue(it.value) }.toSet()
        val role = rolePattern.matchEntire(compact)
        val roles = if (role == null) emptyList() else listOf(listOf(
            pronouns.getValue(role.groupValues[1]), roleVerbs.getValue(role.groupValues[2]),
            pronouns.getValue(role.groupValues[3])).joinToString("|"))
        val time = timePattern.findAll(compact).map { times.getValue(it.value) }.toSet()
        var negativeText = negationExceptions.replace(compact, "·")
        val negation = mutableSetOf<String>()
        for ((value, pattern) in negationScopes) {
            if (pattern.containsMatchIn(negativeText)) {
                negation.add(value)
                negativeText = pattern.replace(negativeText, "·")
            }
        }
        return mapOf("numbers" to numbers.sorted(), "negation" to negation.sorted(),
            "people" to people.sorted(), "time" to time.sorted(), "roles" to roles)
    }

    private fun integer(value: String): BigInteger {
        for ((unit, multiplier) in listOf('亿' to 100000000L, '万' to 10000L)) {
            val index = value.indexOf(unit)
            if (index >= 0) {
                val left = value.substring(0, index)
                val right = value.substring(index + 1)
                return (if (left.isEmpty()) BigInteger.ONE else integer(left)) * BigInteger.valueOf(multiplier) +
                    (if (right.isEmpty()) BigInteger.ZERO else integer(right))
            }
        }
        if (value.none { it in "十百千" }) {
            return BigInteger(value.map { digits[it]?.toString() ?: it.toString() }.joinToString(""))
        }
        var total = BigInteger.ZERO
        var current = ""
        for (char in value) {
            val multiplier = when (char) { '十' -> 10L; '百' -> 100L; '千' -> 1000L; else -> null }
            if (multiplier != null) {
                total += (if (current.isEmpty()) BigInteger.ONE else BigInteger(current)) * BigInteger.valueOf(multiplier)
                current = ""
            } else current += digits[char]?.toString() ?: char.toString()
        }
        return total + if (current.isEmpty()) BigInteger.ZERO else BigInteger(current)
    }

    private fun number(value: String): String? = try {
        val sign = if (value.startsWith('负') || value.startsWith('-')) "-" else ""
        val parts = value.trimStart('负', '-').split(Regex("[.点]"), limit = 2)
        var normalized = sign + integer(parts[0]).toString()
        if (parts.size == 2) normalized += "." + parts[1].map { digits[it]?.toString() ?: it.toString() }.joinToString("")
        BigDecimal(normalized).stripTrailingZeros().toPlainString()
    } catch (_: NumberFormatException) { null }
}
