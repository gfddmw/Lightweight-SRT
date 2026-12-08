---
version: alpha
name: Ink & Aperture (澄砚光学)
description: Audit-verified, accessible Android design system for Lightweight-SRT continuous Chinese Sign Language translation — pairing a 2/3 optical viewfinder with a 1/3 paper transcript stage, 48dp touch ergonomics, 32-frame readiness hairline, and bidirectional face-to-face communication.
colors:
  primary: "#0D6B5E"
  primary-strong: "#084D43"
  on-primary: "#FFFFFF"
  primary-container: "#E2EFEA"
  on-primary-container: "#09423A"
  secondary: "#9A4A07"
  secondary-container: "#FCF1E1"
  on-secondary-container: "#753604"
  tertiary: "#3A5A67"
  surface: "#F5F2EA"
  surface-elevated: "#FDFCFA"
  surface-subtle: "#EAE5DA"
  outline: "#D9D2C5"
  on-surface: "#181B1A"
  on-surface-muted: "#575E5B"
  avatar-bg: "#E6DCD0"
  avatar-ink: "#4A3B2C"
  error: "#B53322"
  on-error: "#FFFFFF"
  error-container: "#FCECE9"
  on-error-container: "#862114"
  viewfinder-bg: "#0F1313"
  viewfinder-scrim: "#101615"
  viewfinder-ink: "#F1F5F4"
  skeleton-hand: "#38D6BA"
  skeleton-active: "#F0B34A"
  dark-surface: "#191E1D"
  dark-surface-elevated: "#212726"
  dark-surface-subtle: "#2A3231"
  dark-outline: "#2E3836"
  dark-on-surface: "#EFECE6"
  dark-on-surface-muted: "#A6B1AD"
  dark-avatar-bg: "#2D3431"
  dark-avatar-ink: "#DFD5C5"
  dark-error: "#F28B7D"
  dark-on-error: "#2B0905"
  dark-primary: "#4AC4B0"
  dark-on-primary: "#062621"
typography:
  face-to-face-display:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 1.36
    letterSpacing: -0.01em
  transcript-hero:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 1.42
    letterSpacing: 0em
  transcript-history:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.46
    letterSpacing: 0em
  gloss-ticker:
    fontFamily: "JetBrains Mono, Noto Sans SC, monospace"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: 0.02em
  headline-lg:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 23px
    fontWeight: 700
    lineHeight: 1.28
    letterSpacing: -0.01em
  title-md:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: 0em
  body-md:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.56
    letterSpacing: 0em
  body-sm:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.46
    letterSpacing: 0em
  label-md:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.01em
  label-sm:
    fontFamily: "Noto Sans SC, PingFang SC, Roboto, sans-serif"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.02em
spacing:
  xs: 4px
  sm: 8px
  md: 12px
  lg: 16px
  xl: 20px
  xxl: 24px
  touch-min: 48px
rounded:
  sm: 8px
  md: 12px
  lg: 16px
  xl: 22px
  full: 9999px
components:
  button-shutter-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.lg}"
    height: "{spacing.touch-min}"
  button-shutter-primary-pressed:
    backgroundColor: "{colors.primary-strong}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.lg}"
    height: "{spacing.touch-min}"
  button-shutter-primary-dark:
    backgroundColor: "{colors.dark-primary}"
    textColor: "{colors.dark-on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.lg}"
    height: "{spacing.touch-min}"
  button-ghost-dock:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.sm}"
    height: "{spacing.touch-min}"
    width: "{spacing.touch-min}"
  button-ghost-dock-active:
    backgroundColor: "{colors.primary-container}"
    textColor: "{colors.on-primary-container}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.sm}"
    height: "{spacing.touch-min}"
    width: "{spacing.touch-min}"
  button-tonal:
    backgroundColor: "{colors.surface-subtle}"
    textColor: "{colors.on-surface}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
    height: "{spacing.touch-min}"
  button-danger:
    backgroundColor: "{colors.error}"
    textColor: "{colors.on-error}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    height: "{spacing.touch-min}"
  button-danger-dark:
    backgroundColor: "{colors.dark-error}"
    textColor: "{colors.dark-on-error}"
    typography: "{typography.label-md}"
    rounded: "{rounded.md}"
    height: "{spacing.touch-min}"
  viewfinder-stage:
    backgroundColor: "{colors.viewfinder-bg}"
    textColor: "{colors.viewfinder-ink}"
    typography: "{typography.label-sm}"
    padding: "{spacing.lg}"
  viewfinder-pill:
    backgroundColor: "{colors.viewfinder-scrim}"
    textColor: "{colors.viewfinder-ink}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.full}"
    padding: "{spacing.sm}"
    height: "{spacing.touch-min}"
  viewfinder-skeleton-marker:
    backgroundColor: "{colors.viewfinder-bg}"
    textColor: "{colors.skeleton-hand}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.full}"
  viewfinder-motion-marker:
    backgroundColor: "{colors.viewfinder-bg}"
    textColor: "{colors.skeleton-active}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.full}"
  transcript-stage:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    typography: "{typography.transcript-hero}"
    rounded: "{rounded.xl}"
    padding: "{spacing.xl}"
  transcript-stage-dark:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.transcript-hero}"
    rounded: "{rounded.xl}"
    padding: "{spacing.xl}"
  transcript-stage-divider-dark:
    backgroundColor: "{colors.dark-outline}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.sm}"
  transcript-latest-line:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    typography: "{typography.transcript-hero}"
    padding: "{spacing.md}"
  transcript-latest-line-dark:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.transcript-hero}"
    padding: "{spacing.md}"
  transcript-history-row:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface-muted}"
    typography: "{typography.transcript-history}"
    padding: "{spacing.xs}"
  transcript-history-row-dark:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-on-surface-muted}"
    typography: "{typography.transcript-history}"
    padding: "{spacing.xs}"
  partner-reply-bubble:
    backgroundColor: "{colors.surface-subtle}"
    textColor: "{colors.on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  partner-reply-bubble-dark:
    backgroundColor: "{colors.dark-surface-subtle}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  gloss-ticker-bar:
    backgroundColor: "{colors.primary-container}"
    textColor: "{colors.on-primary-container}"
    typography: "{typography.gloss-ticker}"
    rounded: "{rounded.sm}"
    padding: "{spacing.sm}"
  status-badge-processing:
    backgroundColor: "{colors.secondary-container}"
    textColor: "{colors.secondary}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.full}"
    padding: "{spacing.sm}"
  status-banner-processing:
    backgroundColor: "{colors.secondary-container}"
    textColor: "{colors.on-secondary-container}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  status-banner-error:
    backgroundColor: "{colors.error-container}"
    textColor: "{colors.on-error-container}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  face-to-face-sheet:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.on-surface}"
    typography: "{typography.face-to-face-display}"
    rounded: "{rounded.xl}"
    padding: "{spacing.xxl}"
  communication-card:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.xl}"
  communication-card-dark:
    backgroundColor: "{colors.dark-surface-elevated}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.xl}"
  avatar-monogram:
    backgroundColor: "{colors.avatar-bg}"
    textColor: "{colors.avatar-ink}"
    typography: "{typography.title-md}"
    rounded: "{rounded.md}"
    size: "{spacing.touch-min}"
  avatar-monogram-dark:
    backgroundColor: "{colors.dark-avatar-bg}"
    textColor: "{colors.dark-avatar-ink}"
    typography: "{typography.title-md}"
    rounded: "{rounded.md}"
    size: "{spacing.touch-min}"
  settings-group-card:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.on-surface}"
    typography: "{typography.title-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.lg}"
  settings-divider-badge:
    backgroundColor: "{colors.outline}"
    textColor: "{colors.on-surface}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.sm}"
  page-header:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    typography: "{typography.headline-lg}"
    padding: "{spacing.lg}"
  input-field:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
    height: "{spacing.touch-min}"
  input-field-dark:
    backgroundColor: "{colors.dark-surface-subtle}"
    textColor: "{colors.dark-on-surface}"
    typography: "{typography.body-md}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
    height: "{spacing.touch-min}"
  chip-accent-info:
    backgroundColor: "{colors.tertiary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.full}"
    padding: "{spacing.sm}"
---

# Lightweight-SRT Design System — Ink & Aperture (澄砚光学)

## Overview

**Ink & Aperture (澄砚光学)** is an audit-verified, editorial-grade Android design system for Lightweight-SRT, an offline-first continuous Chinese Sign Language (CSL) translation application.

It unites two opposing ergonomic environments into one coherent instrument:
1. **Upper 2/3 Optical Viewfinder:** Distraction-free dark framing with sunlit-safe top/bottom vignettes, dual-stroke 77-point hand landmarks, and Haze-blurred matte controls.
2. **Lower Fixed 1/3 Printed Paper Stage:** Warm unbleached paper (`#F5F2EA` light / `#191E1D` dark) where finalized Chinese sentences sit directly on paper with a `3px` Deep Pine left bookmark rule, earlier turns dissolve gently upward, and hearing partner text replies integrate cleanly as tonal stone bubbles.
3. **Bidirectional Face-to-Face Communication:** A single full-screen opaque stationery sheet unifies **Current Translation**, **Personal Communication Card** (persisted offline locally for guests), **180° flip**, and **Partner Quick Text Reply**.

## Colors

- **Primary — Deep Pine (`#0D6B5E`) & Pressed Pine (`#084D43`):** Primary shutter action, active sentence bookmark rule, focused inputs, and online/offline selection (>6.2:1 contrast on white).
- **Warm Paper Hierarchy (`#F5F2EA` / `#FDFCFA` / `#EAE5DA` / `#D9D2C5`):** Mineral paper surfaces plus warm stone (`#EAE5DA`) for partner reply bubbles and segmented tracks.
- **Ink & Avatar Tokens (`#181B1A` / `#575E5B`, Avatar `#E6DCD0` on `#4A3B2C` light & `#2D3431` on `#DFD5C5` dark):** Full Light/Dark token parity with zero hardcoded hex values.
- **Semantic Accents (`#9A4A07` on `#FCF1E1`, `#B53322` / `#862114` on `#FCECE9`):** Strictly functional signals for translation generation, guard warnings, and two-step clear arming.
- **Sunlit-Safe Optical Viewfinder (`#0F1313` / `#101615` / `#38D6BA` / `#F0B34A`) & Night Ink (`#191E1D` / `#212726` / `#2E3836` / `#4AC4B0`):** Top/bottom viewfinder vignettes protect system status bar legibility over bright white walls; a crisp `1dp` `#2E3836` top border clearly separates the dark paper stage from the darkroom viewfinder.

## Typography

- **Face-to-Face Display (`32px` Bold, `1.36`):** Left-aligned stationery display text for both live translations and the Personal Communication Card.
- **Transcript Hero (`22px` SemiBold, `1.42`):** Direct-on-paper latest translation (scales across `A: 18px`, `AA: 22px`, `AAA: 26px`).
- **Transcript History (`15px` Regular, `1.46`):** Previous utterances stacked above with a compact `30px` top fade mask so short conversations never leave empty dead space at the top of the 1/3 stage. When collapsed to 1/3, the immediately preceding turn (`dist = 1`) holds `0.72` opacity for outdoor glanceability before stepping smoothly down (`0.34`, `0.18`).
- **Gloss Ticker (`13px` Medium Monospace, `0.02em`):** Compact sliding-window sign gloss preview shown strictly while active hand tracking is running.
- **UI Chrome (`23px` Headlines, `16px` Titles, `15px` Body, `13px` Helper, `14px`/`12px` Labels):** Strictly locked to the 10-step scale — no fractional or sub-12px sizes.

## Layout

### Main Translator Stage (`home` / `SRTScreen`)
- **Fixed 2/3 Viewfinder + 1/3 Paper Stage (with Short-Viewport Floor & Temporary Expand):** On standard phones, the solid paper stage holds ~34% (`clamp(216px, 34%, 320px)` / Compose `heightIn(min = 210.dp)`) while the viewfinder fills the remaining ~66% (`Modifier.weight(1f)`). On compact 400–440dp split-screen viewports, the minimum height floor protects transcript readability and retry/finish controls without clipping. A quiet `32×3.5px` top handle allows temporarily expanding to ~64% for long history review.
- **Strict 48dp Touch Floor:** Every interactive target (top viewfinder buttons, dock ghost icons, shutter CTA, and per-sentence overflow triggers) enforces a `48dp` (`48px`) minimum hit target, even when the visible glyph or circle is visually compact (`36–40dp`).
- **Single Focus & Zero Status Duplication:** Top-left viewfinder pill reports hardware/engine status only (`本机离线 · 追踪中` / `等待手部` / `生成失败` / `未授权相机`); the 1/3 paper stage owns all sentence states. When a sentence fails, show a calm inline Cinnabar notice explaining why without displaying a manual Retry button.
- **32-Frame Readiness Hairline (Aligned to `GestureEndpointDetector`):** Because on-device auto-endpoint triggers in `400ms` (`UNIFIED_ENDPOINT_MS = 400L`), the `2px` bottom hairline along the primary shutter maps **`bufferedFrames / 32`** (filling smoothly to 32 frames, firing a single subtle ready glint once ready — never looping aimlessly every few seconds).
- **Bidirectional Face-to-Face Sheet (180° Flip & IME-Safe Input):** Triggered by an unmistakable full-screen expand icon in the Action Dock (or empty/no-camera card CTA). Features a top segmented switch (**当前译文 | 我的名片**) and a partner-facing zone combining the display text with **Partner Quick Reply chips** (`好的 / 请稍等 / 往这边走`) and a text input. When **180° Flip** is active, the text and quick reply chips rotate 180° together so the hearing partner can read and single-tap replies upright across a table; if the partner taps the text input field (requiring the upright Android system IME keyboard), the sheet automatically un-flips upright smoothly so typing is never upside-down. Partner replies live in an isolated UI timeline layer (`ConversationTurn`) and never pollute `SentenceTranslationController`'s `previousSentences` context.

### Secondary Screens & Full `SettingsManager` Coverage
- **Preferences (`settings`):** Covers every real DataStore preference without omission — Subtitle size (A/AA/AAA live preview), Live Gloss & banner auto-dismiss duration (`displayDuration`: `3s / 5s / 10s / 常驻`, strictly scoped to provisional gloss/toast overlays while finalized conversation history always persists until cleared), Vibration, Flash-on-translation (`flashOnTranslation`), Skeleton overlay, Hand confidence threshold, Camera auto-focus (`autoFocus`), App language (`zh / en`), User guide sheet, and Reset.
- **Profile & Offline Persistence (`profile`, `edit_profile`):** Foregrounds the offline-persisted Personal Communication Card (available to guests via local DataStore alongside `ttsMuted`), keeping optional cloud backup (`auth` / `register` with password, verification code, registration, and forgot-password flow) as a quiet footer entry.

## Elevation & Depth

- **100% Opaque Full-Screen Modals:** Face-to-Face Display and sheets render on an independent top layer with solid opaque background (`#FDFCFA` / `#212726`) and pause background camera canvas redraws — zero ghosting bleed-through.
- **Sunlit-Safe Top & Bottom Vignettes:** Soft `52px` top and `64px` bottom dark vignettes inside the viewfinder guarantee legible status bars, dual-stroke rangefinder corners, and smooth transition into the paper stage even in direct sunlight.
- **Performance-First Viewfinder Chrome & AGSL Optical Lighting:** Android CameraX `PreviewView` strictly remains in `ImplementationMode.PERFORMANCE` (`SurfaceView`) for minimal camera latency and MediaPipe/ONNX thermal headroom. Viewfinder floating pills therefore use high-contrast `82%` matte dark scrims (`#101615`) with a crisp `1dp` specular top rim highlight rather than forcing `TextureView` backdrop blur. Pure Compose surfaces (aperture rim glow, shutter commit sweep, editorial paper light sweep) use Android 13+ AGSL `RuntimeShader` with zero-dependency `Brush` fallbacks on API 24–32.
- **Dark Mode Crisp Boundary:** Night Ink stage uses `#191E1D` with a crisp `1dp` `#2E3836` top hairline against `#0F1313` viewfinder.

## Shapes

All corners strictly adhere to the 5-token scale (no ad-hoc `9px`, `14px`, `15px`, or `18px` radii):

- **`sm` (`8px`):** Gloss ticker, compact chips, segmented inner indicator.
- **`md` (`12px`):** Ghost dock highlights, text inputs, partner reply bubbles, inline banners, avatar monograms, and segmented tracks.
- **`lg` (`16px`):** Primary shutter button ("完成这句"), communication card, and settings group cards.
- **`xl` (`22px`):** Top arch of the 1/3 paper stage.
- **`full` (`9999px`):** Viewfinder status pill, circular viewfinder utility buttons, and switches.

## Components

- **Shutter Primary Button ("完成这句"):** Uses a clear commit/return icon (not a static checkmark, avoiding "already done" confusion); morphs briefly into a drawn checkmark on commit, depresses physically on press, and embeds the `2px` 32-frame readiness hairline along its bottom edge.
- **Four Unambiguous Ghost Dock Actions (`48×48dp` hit areas):**
  1. **TTS Audio:** Active dot + animated soundwave arcs while speaking; micro-shake on mute.
  2. **Face-to-Face Expand (Unambiguous Expand Icon):** Opens the opaque bidirectional Face-to-Face sheet (`当前译文 | 我的名片` + 180° flip + partner reply).
  3. **Copy All:** Morphs into a checkmark for 1.25s upon copy.
  4. **Two-Step Clear:** First tap arms in Cinnabar (`清空`); second tap clears.
- **Per-Sentence Overflow (`48dp` hit target / Long-Press):** Reveals an inline action pill (`朗读此句 · 放大展示 · 复制`) for any sentence including history.
- **Semantic Accessibility & Dark Error Contrast:** Every icon-only button and toggle must declare explicit accessibility labels (`contentDescription` / `aria-label`, `Role.Switch` / `aria-checked`). In Night Ink dark mode, solid error actions use bright coral `#F28B7D` with deep mahogany ink `#2B0905` (>8.5:1 AAA) instead of low-contrast white-on-red.

## Do's and Don'ts

- Do enforce `48dp` minimum touch targets across every interactive button, including compact viewfinder icons and per-sentence triggers.
- Do render full-screen overlays (Face-to-Face / Communication Card) as 100% opaque top-level layers that completely occlude the viewfinder and pause background canvas animations.
- Do keep static elements at `opacity: 1` by default so interrupted transitions or reduced-motion settings never leave UI washed out or invisible.
- Do disable the primary "完成这句" shutter when no active signing gesture is buffered so users never tap an inactive submit button.
- Do stick strictly to the 5-step radius scale (`8 / 12 / 16 / 22 / full`) and semantic Light/Dark tokens with zero inline hardcoded colors.
- Don't run gratuitous idle glint loops on the shutter button or chase the `400ms` endpoint with a slow countdown timer.
- Don't omit any persisted `SettingsManager` preference or hide guest-friendly offline Communication Card editing behind login.
