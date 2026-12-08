#!/usr/bin/env python3
"""
Generate strongly-typed Jetpack Compose tokens (`DesignTokens.kt`) from
Google DESIGN.md + W3C DTCG export (`design-tokens.dtcg.json`).

Combines:
- Official BOM-free W3C DTCG JSON (`android/design-tokens.dtcg.json`) for colors,
  spacing, rounded radii, and typography primitives.
- `android/DESIGN.md` YAML frontmatter for `lineHeight` and `components`
  (not yet emitted by `@google/design.md` v0.4.0 DTCG exporter).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESIGN_MD = ROOT / "android" / "DESIGN.md"
DEFAULT_DTCG = ROOT / "android" / "design-tokens.dtcg.json"
DEFAULT_OUTPUT = (
    ROOT
    / "android"
    / "app"
    / "src"
    / "main"
    / "java"
    / "com"
    / "example"
    / "srt_app"
    / "ui"
    / "theme"
    / "DesignTokens.kt"
)

REF_PATTERN = re.compile(r"^\{([a-zA-Z0-9_-]+)\.([a-zA-Z0-9_-]+)\}$")


def to_pascal(name: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[-_]+", name) if part)


def parse_frontmatter(design_md: Path) -> dict[str, Any]:
    text = design_md.read_text(encoding="utf-8")
    match = re.match(r"^---\r?\n(.*?)\r?\n---", text, flags=re.S)
    if not match:
        raise ValueError(f"Missing YAML frontmatter in {design_md}")
    data = yaml.safe_load(match.group(1))
    if not isinstance(data, dict):
        raise ValueError("Frontmatter must parse to a YAML mapping")
    return data


def hex_to_compose_argb(hex_str: str) -> str:
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) == 6:
        return f"0xFF{cleaned.upper()}"
    if len(cleaned) == 8:
        # CSS #RRGGBBAA -> Compose 0xAARRGGBB
        return f"0x{cleaned[6:8].upper()}{cleaned[0:6].upper()}"
    raise ValueError(f"Unsupported hex color: {hex_str}")


def parse_dimension_value(raw: Any) -> float:
    if isinstance(raw, dict) and "value" in raw:
        return float(raw["value"])
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        m = re.match(r"^(-?\d+(?:\.\d+)?)(px|dp|sp|em|rem)?$", raw.strip())
        if m:
            return float(m.group(1))
    raise ValueError(f"Unsupported dimension: {raw!r}")


def format_num(v: float) -> str:
    return str(int(v)) if v == int(v) else f"{v:g}"


def resolve_ref(value: str, expected_group: str) -> str:
    m = REF_PATTERN.match(value.strip())
    if not m:
        raise ValueError(f"Expected token reference in {expected_group}, got: {value!r}")
    group, token_name = m.group(1), m.group(2)
    group_map = {
        "colors": "Colors",
        "typography": "Typography",
        "rounded": "Rounded",
        "spacing": "Spacing",
    }
    if group != expected_group:
        raise ValueError(f"Expected group '{expected_group}', got '{group}' in {value!r}")
    return f"{group_map[group]}.{to_pascal(token_name)}"


def generate_kotlin(dtcg: dict[str, Any], frontmatter: dict[str, Any]) -> str:
    colors = {k: v for k, v in dtcg.get("color", {}).items() if not k.startswith("$")}
    spacing = {k: v for k, v in dtcg.get("spacing", {}).items() if not k.startswith("$")}
    rounded = {k: v for k, v in dtcg.get("rounded", {}).items() if not k.startswith("$")}
    typography = {k: v for k, v in dtcg.get("typography", {}).items() if not k.startswith("$")}

    fm_typo = frontmatter.get("typography", {})
    fm_components = frontmatter.get("components", {})

    lines: list[str] = [
        "// GENERATED FILE — DO NOT EDIT DIRECTLY.",
        "// Source of truth: android/DESIGN.md + android/design-tokens.dtcg.json",
        "// Regenerate with: npm --prefix android/design-system run sync:compose",
        "",
        "package com.example.srt_app.ui.theme",
        "",
        "import androidx.compose.foundation.shape.RoundedCornerShape",
        "import androidx.compose.ui.graphics.Color",
        "import androidx.compose.ui.text.TextStyle",
        "import androidx.compose.ui.text.font.FontFamily",
        "import androidx.compose.ui.text.font.FontWeight",
        "import androidx.compose.ui.unit.Dp",
        "import androidx.compose.ui.unit.dp",
        "import androidx.compose.ui.unit.em",
        "import androidx.compose.ui.unit.sp",
        "",
        "data class SrtComponentToken(",
        "    val backgroundColor: Color,",
        "    val textColor: Color,",
        "    val typography: TextStyle? = null,",
        "    val rounded: RoundedCornerShape? = null,",
        "    val padding: Dp? = null,",
        "    val height: Dp? = null,",
        "    val width: Dp? = null,",
        "    val size: Dp? = null,",
        ")",
        "",
        "object DesignTokens {",
        "    object Colors {",
    ]

    for key, node in colors.items():
        hex_val = node["$value"]["hex"]
        lines.append(f"        val {to_pascal(key)} = Color({hex_to_compose_argb(hex_val)})")
    lines.append("    }")
    lines.append("")

    lines.append("    object Spacing {")
    for key, node in spacing.items():
        val = format_num(parse_dimension_value(node["$value"]))
        lines.append(f"        val {to_pascal(key)}: Dp = {val}.dp")
    lines.append("    }")
    lines.append("")

    lines.append("    object Rounded {")
    for key, node in rounded.items():
        val = parse_dimension_value(node["$value"])
        if val >= 9999:
            lines.append(f"        val {to_pascal(key)} = RoundedCornerShape(percent = 50)")
        else:
            lines.append(f"        val {to_pascal(key)} = RoundedCornerShape({format_num(val)}.dp)")
    lines.append("    }")
    lines.append("")

    lines.append("    object Typography {")
    for key, node in typography.items():
        tv = node["$value"]
        fm_tv = fm_typo.get(key, {})
        font_family_str = str(tv.get("fontFamily", fm_tv.get("fontFamily", "sans-serif")))
        font_family = "FontFamily.Monospace" if "mono" in font_family_str.lower() else "FontFamily.SansSerif"
        font_size = parse_dimension_value(tv["fontSize"])
        font_weight = int(tv["fontWeight"])
        letter_spacing_em = parse_dimension_value(tv.get("letterSpacing", 0.0))
        lh_mult = float(fm_tv.get("lineHeight", 1.4))
        line_height_sp = round(font_size * lh_mult, 1)

        ls_val = format_num(letter_spacing_em)
        ls_expr = f"({ls_val}).em" if letter_spacing_em < 0 else f"{ls_val}.em"

        lines.extend([
            f"        val {to_pascal(key)} = TextStyle(",
            f"            fontFamily = {font_family},",
            f"            fontWeight = FontWeight({font_weight}),",
            f"            fontSize = {format_num(font_size)}.sp,",
            f"            lineHeight = {format_num(line_height_sp)}.sp,",
            f"            letterSpacing = {ls_expr},",
            "        )",
        ])
    lines.append("    }")
    lines.append("")

    lines.append("    object Components {")
    for comp_key, props in fm_components.items():
        bg = resolve_ref(props["backgroundColor"], "colors")
        fg = resolve_ref(props["textColor"], "colors")
        args = [f"backgroundColor = {bg}", f"textColor = {fg}"]
        if "typography" in props:
            args.append(f"typography = {resolve_ref(props['typography'], 'typography')}")
        if "rounded" in props:
            args.append(f"rounded = {resolve_ref(props['rounded'], 'rounded')}")
        for dim_prop in ("padding", "height", "width", "size"):
            if dim_prop in props:
                args.append(f"{dim_prop} = {resolve_ref(props[dim_prop], 'spacing')}")
        lines.append(f"        val {to_pascal(comp_key)} = SrtComponentToken(")
        for arg in args:
            lines.append(f"            {arg},")
        lines.append("        )")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Jetpack Compose DesignTokens.kt")
    parser.add_argument("--design-md", type=Path, default=DEFAULT_DESIGN_MD)
    parser.add_argument("--dtcg", type=Path, default=DEFAULT_DTCG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dtcg_bytes = args.dtcg.read_bytes()
    if dtcg_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"UTF-8 BOM detected in {args.dtcg}; re-run android/design-system/export.mjs")
    dtcg = json.loads(dtcg_bytes.decode("utf-8"))
    frontmatter = parse_frontmatter(args.design_md)

    kotlin_src = generate_kotlin(dtcg, frontmatter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(kotlin_src, encoding="utf-8", newline="\n")
    print(
        f"Generated {args.out} "
        f"({len([k for k in dtcg.get('color', {}) if not k.startswith('$')])} colors, "
        f"{len(dtcg.get('typography', {}))} typography, "
        f"{len(frontmatter.get('components', {}))} components)"
    )


if __name__ == "__main__":
    main()
