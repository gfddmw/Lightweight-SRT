"""Dependency-free lexical critical-fact proxies and conservative sentence guard.

This is NOT a semantic parser or a semantic-accuracy metric. Facts are unique
lexical sets, not counts. Coverage: decimal/integer
Arabic and common Chinese numbers, personal pronouns (third-person gender is
equivalent), listed relative-time aliases, and common negation/aspect scopes.
Additionally, a closed rule recognizes only single-clause pronoun-verb-pronoun
bindings for 喜欢/喜爱, 帮助/帮, and 讨厌/厌恶, with listed modifiers. Unknown roles remain
empty; in particular, two pronouns before the verb do not imply CSL role order.
Names, implicit subjects, coreference, other predicates, units, complex
dates, double negation and arbitrary paraphrases are not generally resolved.
Consequently both missed meaning changes and false rejections remain possible.
Measure guard coverage/rejections separately; do not discard rejected examples
from quality scoring. An empty hypothesis loses all explicit reference facts.

The invented shared contract is data/contracts/sentence-critical-cases.json.
No dataset-specific or Test-derived rules are used here.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
import re
from typing import Iterable, Sequence

CATEGORIES = ("numbers", "negation", "people", "time", "roles")
# Ratio of relative weights among the returned candidates, NOT probability of
# correctness. Initial conservative policy; calibrate only on Dev and freeze.
AMBIGUITY_WEIGHT_RATIO = 0.80

_DIGITS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
_NUMERAL = re.compile(r"[负-]?[0-9零〇一二两三四五六七八九十百千万亿]+(?:[.点][0-9零〇一二两三四五六七八九]+)?")
_NON_NUMERIC = re.compile("一直|一定|一起|一样|一边|一般|一旦|一切|一向|一下|一会儿?|一点儿?(?![0-9零〇一二两三四五六七八九])|(?<![0-9零〇一二两三四五六七八九十百千万亿])(?:万一|千万(?=[别不]))|看一看|试一试|想一想")
_UNIT = re.compile(r"^(?:岁|年|月|日|天|小时|分钟|秒|点|元|块|角|分|米|公里|厘米|斤|公斤|克|度|个|人|本|只|条|张|件|辆|杯|瓶|次|遍|支|首|朵|片|棵|束|套|双|把|间|座|台|门|袋|盘|碗|顿|幅|封|页|册|架|头|匹|所|位|名|百|千|万|亿)")
_PRONOUNS = {
    "我们": "first_plural", "咱们": "first_plural", "我": "first_singular", "本人": "first_singular",
    "你们": "second_plural", "您们": "second_plural", "你": "second_singular", "您": "second_singular",
    "他们": "third_plural", "她们": "third_plural", "它们": "third_plural",
    "他": "third_singular", "她": "third_singular", "它": "third_singular",
}
_PERSON = re.compile("|".join(sorted(_PRONOUNS, key=len, reverse=True)))
# Deliberately closed, invented-rule coverage, not a general Chinese/CSL parser.
# Full-clause matching avoids guessing in possessives, passive/embedded clauses,
# names, multiple clauses, or object-before-subject gloss constructions.
_ROLE_VERBS = {"喜欢": "like", "喜爱": "like", "帮助": "help", "帮": "help",
               "讨厌": "hate", "厌恶": "hate"}
_ROLE_MODIFIERS = "非常|真的|特别|一直|总是|从来|已经|可以|没有|不再|并|根本|还|也|都|很|真|会|能|不|没|只"
_ROLE = re.compile(
    rf"(?P<subject>{_PERSON.pattern})(?:{_ROLE_MODIFIERS})*"
    rf"(?P<predicate>{'|'.join(sorted(_ROLE_VERBS, key=len, reverse=True))})"
    rf"(?:了|过|着)?(?P<object>{_PERSON.pattern})(?:了|啊|呀|呢|吧)?[。！？.!?]?"
)
_TIMES = {
    "大前天": "three_days_ago", "大后天": "in_three_days", "前天": "day_before_yesterday", "后天": "day_after_tomorrow",
    "今天": "today", "今日": "today", "昨天": "yesterday", "昨日": "yesterday", "明天": "tomorrow", "明日": "tomorrow",
    "今年": "this_year", "本年": "this_year", "去年": "last_year", "明年": "next_year", "前年": "year_before_last", "后年": "year_after_next",
    "现在": "now", "此刻": "now", "目前": "now", "刚才": "just_now", "刚刚": "just_now",
    "早上": "morning", "早晨": "morning", "上午": "morning", "中午": "noon",
    "下午": "afternoon", "晚上": "evening", "夜晚": "evening", "今晚": "tonight", "今夜": "tonight", "今天晚上": "tonight", "今日晚上": "tonight",
    "上周": "last_week", "上星期": "last_week", "本周": "this_week", "这周": "this_week", "这星期": "this_week",
    "下周": "next_week", "下星期": "next_week", "上个月": "last_month", "这个月": "this_month", "本月": "this_month", "下个月": "next_month",
}
_TIME = re.compile("|".join(sorted(_TIMES, key=len, reverse=True)))
_NEGATION_EXCEPTIONS = re.compile("不得不|不能不|不仅|不但|不错|不得了|不得已|不管|不论|不约而同|不久|不然|不知不觉|没关系|没问题|没错|差不多|特别|别人|别的|别处|别致|告别|区别|分别|个别|性别|未来")
_NEGATION_SCOPES = (
    ("not_always", re.compile(r"(?:不(?:能|可以|可|是|会)?|没(?:有)?)(?:一直|总是|总|永远)")),
    ("never", re.compile(r"(?:一直|总是|总|永远)(?:不(?:能|可)?|没(?:有)?)|从(?:来)?(?:不|没(?:有)?)|未曾|不曾")),
    ("not_yet", re.compile(r"(?:还|尚)(?:未|没(?:有)?)")),
    ("not_necessarily", re.compile(r"不一定|未必")),
    ("not_all", re.compile(r"不(?:完全|全|都)|并非所有")),
    ("no_longer", re.compile(r"不再|再也不")),
    ("no_need", re.compile(r"不必|不用|无需|没(?:有)?必要|不需要")),
    ("negative", re.compile(r"不(?:能|要|可|是|会)?|没(?:有)?|未|别|禁止|不得|非(?=法)")),
)


def _integer(value: str) -> int:
    """Common positional Chinese notation, including digit-by-digit years."""
    for unit, multiplier in (("亿", 100_000_000), ("万", 10_000)):
        if unit in value:
            left, right = value.split(unit, 1)
            return (_integer(left) if left else 1) * multiplier + (_integer(right) if right else 0)
    if not any(c in value for c in "十百千"):
        return int("".join(str(_DIGITS[c]) if c in _DIGITS else c for c in value))
    total, current = 0, ""
    for char in value:
        if char in "十百千":
            total += (int(current) if current else 1) * {"十": 10, "百": 100, "千": 1000}[char]
            current = ""
        else:
            current += str(_DIGITS[char]) if char in _DIGITS else char
    return total + (int(current) if current else 0)


def _number(value: str) -> str | None:
    sign = "-" if value.startswith(("负", "-")) else ""
    value = value.lstrip("负-")
    try:
        parts = re.split(r"[.点]", value, maxsplit=1)
        normalized = sign + str(_integer(parts[0]))
        if len(parts) == 2:
            normalized += "." + "".join(str(_DIGITS[c]) if c in _DIGITS else c for c in parts[1])
        return format(Decimal(normalized).normalize(), "f")
    except (ValueError, KeyError, InvalidOperation):
        return None


def extract_critical_facts(text: str, gloss: bool = False) -> dict[str, list[str]]:
    """Return category -> sorted unique normalized lexical facts.

    Gloss mode alone recognizes CSL's explicit adjacent 今天 年龄 convention as
    今年. Age words elsewhere never change ordinary 今天 into 今年.
    """
    compact = re.sub(r"\s+", "", text)
    if gloss:
        compact = compact.replace("今天年龄", "今年年龄")
    facts: dict[str, set[str]] = {category: set() for category in CATEGORIES}
    numeric_text = _NON_NUMERIC.sub("·", compact)
    standalone = {token for token in text.split() if _NUMERAL.fullmatch(token)} if gloss else set()
    for match in _NUMERAL.finditer(numeric_text):
        token = match.group()
        # Bare single Chinese digits often occur inside words (统一/唯一等).
        # Keep quantities/ordinals, explicit gloss tokens and all Arabic digits.
        if len(token) == 1 and token in _DIGITS and not (
            _UNIT.match(numeric_text[match.end():]) or
            re.match(r"^[。！？，、；：.!?,;:]?$", numeric_text[match.end():]) or
            numeric_text[max(0, match.start() - 1):match.start()] == "第" or token in standalone
        ):
            continue
        normalized = _number(token)
        if normalized is not None:
            facts["numbers"].add(normalized)
    person_text = compact.replace("其他", "其·").replace("吉他", "吉·")
    facts["people"].update(_PRONOUNS[match.group()] for match in _PERSON.finditer(person_text))
    role = _ROLE.fullmatch(compact)
    if role:
        facts["roles"].add("|".join((_PRONOUNS[role['subject']],
                                    _ROLE_VERBS[role['predicate']], _PRONOUNS[role['object']])))
    facts["time"].update(_TIMES[match.group()] for match in _TIME.finditer(compact))
    negative_text = _NEGATION_EXCEPTIONS.sub("·", compact)
    for value, pattern in _NEGATION_SCOPES:
        if pattern.search(negative_text):
            facts["negation"].add(value)
            negative_text = pattern.sub("·", negative_text)
    return {category: sorted(values) for category, values in facts.items()}


def _critical_difference(left: dict[str, list[str]], right: dict[str, list[str]]) -> bool:
    """Unknown roles cannot establish a conflict; lexical facts stay mandatory."""
    return any(left[c] != right[c] for c in CATEGORIES if c != "roles") or bool(
        left["roles"] and right["roles"] and left["roles"] != right["roles"])


def validate_critical_meaning(
    gloss: str, sentence: str, alternatives: Sequence[tuple[str, float]] = (),
) -> str | None:
    """Mirror Android's guard; return failure enum name or None (not approval).

    Compare supported lexical facts and roles only when both role parses are
    known. An unknown role parse is neither approval nor evidence of a conflict.
    An added Chinese 一 before
    a classifier may be an indefinite article: allow an added normalized 1 when
    no source number exists, unless it is an Arabic digit or a measured quantity
    (e.g. 一岁/一天). Source explicit 1 is still protected. Ambiguity examines up
    to three returned candidates with finite positive weights including primary.
    """
    source = extract_critical_facts(gloss, gloss=True)
    valid = [(text, float(weight)) for text, weight in alternatives[:3]
             if math.isfinite(float(weight)) and float(weight) > 0]
    if valid:
        best_weight = max(weight for _, weight in valid)
        for candidate, weight in valid:
            if weight / best_weight >= AMBIGUITY_WEIGHT_RATIO and _critical_difference(
                    extract_critical_facts(candidate, gloss=True), source):
                return "AmbiguousRecognition"
    output = extract_critical_facts(sentence)
    if not source["numbers"] and output["numbers"] == ["1"]:
        # Only article/classifier 一 is exempt, never 一岁/一天/一元 etc.
        reduced = re.sub(r"一(?=[个本只条张件辆杯瓶所位名支首朵片棵束套双把间座台门袋盘碗顿幅封页册架头匹])", "", sentence)
        if not extract_critical_facts(reduced)["numbers"]:
            output["numbers"] = []
    if _critical_difference(source, output):
        return "ChangedCriticalMeaning"
    return None


def score_critical_facts(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    """Micro scores on supported fact sets; no semantic accuracy is implied.

    Per-category fields: precision, recall, f1 (None if denominator undefined),
    true_positive_count, reference_count, hypothesis_count, eligible_sample_count
    (either side has category facts), missing_count, hallucinated_count. Global
    fields: sample_count, critical_eligible_count (either side has any fact),
    critical_exact_count/rate (eligible-only; None with no eligible samples),
    missing_count, hallucinated_count. Empty hypotheses after abstention count
    missing reference facts. Extra facts are counted even on empty references.
    Roles also report reference/hypothesis eligible and comparable sample counts,
    coverage_rate (either parse / all samples), and comparable_rate (both / all).
    Unlike the guard's conflict-only rule, unknown hypothesis roles lose known
    reference bindings here, so abstentions cannot improve role recall.
    """
    refs, hyps = list(references), list(hypotheses)
    if len(refs) != len(hyps):
        raise ValueError("references and hypotheses must have equal lengths")
    result = {category: dict(true_positive_count=0, reference_count=0, hypothesis_count=0,
                            eligible_sample_count=0, missing_count=0, hallucinated_count=0)
              for category in CATEGORIES}
    eligible = exact = 0
    role_reference_eligible = role_hypothesis_eligible = role_comparable = 0
    for reference, hypothesis in zip(refs, hyps):
        ref, hyp = extract_critical_facts(reference), extract_critical_facts(hypothesis)
        role_reference_eligible += int(bool(ref["roles"]))
        role_hypothesis_eligible += int(bool(hyp["roles"]))
        role_comparable += int(bool(ref["roles"] and hyp["roles"]))
        has_facts = any(ref[c] or hyp[c] for c in CATEGORIES)
        eligible += int(has_facts)
        exact += int(has_facts and ref == hyp)
        for category in CATEGORIES:
            r, h = set(ref[category]), set(hyp[category])
            score = result[category]
            score["true_positive_count"] += len(r & h)
            score["reference_count"] += len(r)
            score["hypothesis_count"] += len(h)
            score["eligible_sample_count"] += int(bool(r or h))
            score["missing_count"] += len(r - h)
            score["hallucinated_count"] += len(h - r)
    for score in result.values():
        tp, nr, nh = score["true_positive_count"], score["reference_count"], score["hypothesis_count"]
        score["precision"] = tp / nh if nh else None
        score["recall"] = tp / nr if nr else None
        score["f1"] = 2 * tp / (nr + nh) if nr + nh else None
    result["roles"].update(
        reference_eligible_sample_count=role_reference_eligible,
        hypothesis_eligible_sample_count=role_hypothesis_eligible,
        comparable_sample_count=role_comparable,
        coverage_rate=result["roles"]["eligible_sample_count"] / len(refs) if refs else None,
        comparable_rate=role_comparable / len(refs) if refs else None)
    result.update(sample_count=len(refs), critical_eligible_count=eligible,
                  critical_exact_count=exact, critical_exact_rate=exact / eligible if eligible else None,
                  missing_count=sum(result[c]["missing_count"] for c in CATEGORIES),
                  hallucinated_count=sum(result[c]["hallucinated_count"] for c in CATEGORIES))
    return result
