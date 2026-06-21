# Redesign the cloze-reader query options as an RPG-dialogue inquiry panel

## Context

The cloze-reader frontend at `~/Quimbot/cloze-reader/` exposes a per-blank chat helper with four canned questions: **Part of Speech, Sentence Role, Word Category, Synonym** (defined in `conversationManager.js:11-16`). Today the chooser renders as a plain `<select>` dropdown inside a stock Tailwind modal (`chatInterface.js:47-53` + `loadQuestionButtons()` at `162-191`), with no visual relationship to the rest of the app's typewriter/aged-paper aesthetic and no kinship with the bracketed "Skip" button living in the sticky footer (`index.html:61`).

The user wants the chooser reskinned as a **"game-prod-ready, RPG-hinted dialogue panel"** — a TTRPG-style skill-check array — while preserving every backend behavior (questions, prompts, per-blank usage tracking) and harmonizing with the existing footer Skip button rather than touching it.

Decisions locked via clarifying questions:
1. **Skill label tone:** evocative-literary — `[GRAMMAR]`, `[STRUCTURE]`, `[ESSENCE]`, `[LEXICON]`.
2. **Layout:** always-visible vertical list of all 4 choices; consulted ones get a sepia strikethrough.
3. **Delivery:** standalone preview HTML first → user review → live patch.

## Aesthetic direction: "Loremaster's Inquiry"

A TTRPG character-sheet choice array, layered ON the existing typewriter palette (no aesthetic reset). Two new accents, used sparingly:

- **`--skill-tag-ink: #3a5a5e`** — desaturated sage/arcane teal for the bracketed `[SKILL]` tags and the `▸` chevron. Distinct from the existing `--typewriter-ribbon: #8b5cf6` (decorative purple) and the amber hints palette (`#f59e0b`) so it reads as game-system metadata, not decoration.
- **`--consulted-ink: #9a8f7a`** — muted sepia for the strikethrough/disabled "consulted" state.

The skill-tag font is **Special Elite** (already imported in `index.html:8` but currently only used on the leaderboard) — typewriter-meets-game-system feel for free. Body uses the existing system stack. The `.skill-choice` row borrows the **2px solid black border + 3D-pressed shadow + 0.15s ease transitions** convention from `.typewriter-button` (`styles.css:363-413`) so the panel reads as a sibling of the footer Skip button.

## Skill-tag mapping (preserves all 4 existing types verbatim)

| Existing `type` (conversationManager.js:11-16) | Skill tag | Action verb shown |
|---|---|---|
| `part_of_speech` | `[GRAMMAR]` | Probe its function. |
| `sentence_role` | `[STRUCTURE]` | Trace its role. |
| `word_category` | `[ESSENCE]` | Discern its kind. |
| `synonym` | `[LEXICON]` | Summon a kindred word. |

Mapping lives as a single `INQUIRE_MAP` const in `chatInterface.js`. If a future question type is added, the renderer falls back gracefully to the original `question.text`.

## Per-blank "use" mechanic (already in code — no backend change)

`ChatService.blankQuestions: Map<blankId, Set<questionType>>` (`conversationManager.js:7`) plus `getSuggestedQuestions(blankId)` (`conversationManager.js:149-156`) already returns `[{text, type, used: boolean}]`. The redesign reuses this verbatim — `used: true` triggers the `.skill-choice--used` class (strikethrough + sepia + `aria-disabled`).

## Layout / interaction spec

```
┌──────────────────────────────────────────────────────────┐
│  INQUIRE · word #3                                  [✕]  │  ← chat-title
├──────────────────────────────────────────────────────────┤
│                                                          │
│  (transcript: dialogue-response rows appear here)        │  ← #chat-messages
│                                                          │
├──── SKILL CHECKS ────────────────────────────────────────┤
│                                                          │
│  ▸ [GRAMMAR]    Probe its function.                      │  ← .skill-choice
│  ▸ [STRUCTURE]  Trace its role.                          │
│  ▸ [LEXICON]    Summon a kindred word.                   │
│  ▸ [ESSENCE]    ̶D̶i̶s̶c̶e̶r̶n̶ ̶i̶t̶s̶ ̶k̶i̶n̶d̶.    · consulted     │  ← .skill-choice--used
│                                                          │
└──────────────────────────────────────────────────────────┘
```

- Each `.skill-choice` is `<li><button>` (keyboard-reachable, ARIA-correct).
- **Hover (not used):** chevron slides right 4px, tag background fills teal, a faint 1px underline draws under the action verb (200ms).
- **Click:** button gets `aria-disabled`, `.skill-choice--used` applied immediately (optimistic), AI request fires, response slides into the transcript as a `.dialogue-response` frame with matching `[GRAMMAR]` prefix and a 2px teal left-rule. `@keyframes inquiry-reveal` does a 250ms translateY(-4px) + opacity fade.
- **Focus:** visible ring (3px box-shadow, matching the existing `.typewriter-button:focus` convention at `styles.css:407-413`).
- **ESC** (existing handler at `chatInterface.js:76-78`): unchanged — still closes modal.
- **Tab:** cycles through 4 visible choices then close button. No focus trap needed (existing modal has none and the request didn't ask for one).

## Deliverable 1 — Standalone preview (built FIRST)

**New file:** `/home/milwrite/Desktop/unsloth/cloze-reader/scratch/rpg-inquiry-preview.html`

Single self-contained HTML — inline `<style>` and `<script>`, no build step, no external deps beyond the two fonts already in the live app (Special Elite via Google Fonts + system stack). Demonstrates:

- Full inquiry panel with all 4 skill choices.
- One choice pre-marked `consulted` so the strikethrough state is visible at load.
- Click-to-consult flow: instant button state change + 600ms fake "Cluemaster is thinking" typing dots + canned `.dialogue-response` row insertion (no network).
- Mock sticky footer rendering the **existing `.typewriter-button` Skip** so the user can confirm the panel and footer harmonize.
- Top toggle to flip between the new panel and the original `<select>` for direct A/B comparison.
- Mobile breakpoint (≤480px) so tap targets ≥44×44px can be inspected on phone-width.

**Open with:** `cd /home/milwrite/Desktop/unsloth/cloze-reader/scratch && python3 -m http.server 8765` → `http://localhost:8765/rpg-inquiry-preview.html`.

## Deliverable 2 — Live patch (only after preview sign-off)

Constrained to **two files**. Concrete change-set in execution order:

### A. `~/Quimbot/cloze-reader/src/styles.css` — append only
Append a `/* === RPG inquiry panel ============================ */` section (~140 lines) defining:
- `--skill-tag-ink`, `--consulted-ink` CSS variables under `:root`.
- `.inquiry-panel` (container, replaces dropdown wrapper).
- `.inquiry-heading` (the "SKILL CHECKS" rule).
- `.skill-choice` (the `<li><button>` row).
- `.skill-tag` (the `[GRAMMAR]` pill — Special Elite, teal ink, monospace caps).
- `.skill-action` (the action-verb text).
- `.skill-choice--used` (sepia strikethrough + non-clickable + `cursor: not-allowed`).
- `.skill-choice:hover/:focus/:active` mirroring `.typewriter-button` interaction language.
- `.dialogue-response` (the AI-response frame, left-rule teal, parchment background, Special Elite skill-tag prefix).
- `@keyframes inquiry-reveal` (250ms fade-up).
- `@media (max-width: 480px)` mobile compaction.

### B. `~/Quimbot/cloze-reader/src/chatInterface.js`
1. **Top of file** — add:
   ```js
   const INQUIRE_MAP = {
     part_of_speech: { tag: 'GRAMMAR',   action: 'Probe its function.' },
     sentence_role:  { tag: 'STRUCTURE', action: 'Trace its role.' },
     word_category:  { tag: 'ESSENCE',   action: 'Discern its kind.' },
     synonym:        { tag: 'LEXICON',   action: 'Summon a kindred word.' },
   };
   ```
2. **Modal markup at lines 47-53** — replace the `<div class="p-4 border-t"><select…></select></div>` block with:
   ```html
   <div class="inquiry-panel">
     <div class="inquiry-heading">SKILL CHECKS</div>
     <ol id="inquiry-list" role="menu"></ol>
   </div>
   ```
3. **`loadQuestionButtons()` (lines 162-191)** — rename to `loadInquiryChoices()` and rewrite to render `<li><button class="skill-choice" data-type="…">` rows from the existing `this.game.getSuggestedQuestionsForBlank(this.activeChatBlank)` return value. Apply `skill-choice--used` + `aria-disabled` when `question.used === true`. Wire one delegated click listener (idempotent — only attach if `#inquiry-list` lacks a marker attribute, to avoid duplicate listeners across reopens).
4. **Title strings** — `chatInterface.js:24` ("Chat about Word #1") and `:88` ("Help with Word #${…}") → `INQUIRE · word #${…}` for thematic continuity.
5. **`addMessageToChat()` (lines 260-281)** — accept an optional fourth arg `skillType`, forward it to `displayMessage()` so AI responses render with the matching `[GRAMMAR]` prefix.
6. **`displayMessage()` (lines 136-155)** — when `!isUser && skillType`, render as a `.dialogue-response` row with the bracketed tag prefix instead of the current `.bg-gray-100` bubble.
7. **`askQuestion()` (line 224)** — pass `questionType` when calling `addMessageToChat('Cluemaster', responseText, false, questionType)`.

Nothing else changes. No other files touched.

## Files NOT modified (explicit non-goals)

- **`conversationManager.js`** — question array, prompts, fallbacks all preserved. The redesign is presentation-only.
- **`index.html`** — sticky footer / Skip button left untouched. The chat modal is built at runtime by `chatInterface.js`, so no HTML edits needed there either.
- **`app.js`** — `setupChatButtons()` and the per-blank chat-icon triggers are unchanged.
- **Static `hints-box`** (`index.html:42-45`) — passage-level hints, separate concern, not in scope.

## Critical files to revisit during implementation

| File | Lines | Why |
|---|---|---|
| `~/Quimbot/cloze-reader/src/chatInterface.js` | 47-53, 162-191, 136-155, 260-281, 24, 88, 224 | All edit sites listed above |
| `~/Quimbot/cloze-reader/src/conversationManager.js` | 11-16, 149-156 | Source of truth for question types and `used` flag (read-only reference) |
| `~/Quimbot/cloze-reader/src/styles.css` | 253-261, 363-413 | CSS variables + `.typewriter-button` to harmonize with |
| `~/Quimbot/cloze-reader/index.html` | 56-76 | Footer Skip — must visually harmonize, must not be edited |

## Verification

### Preview (Deliverable 1)
- Open `rpg-inquiry-preview.html` in Chrome + Firefox. Confirm visually:
  - Special Elite renders on `[SKILL]` tags (typewriter feel).
  - Skill-tag teal `#3a5a5e` is legible on `#fefcf7` paper (≥ WCAG AA 4.5:1 contrast).
  - Consulted strikethrough reads as "used" without feeling broken.
  - Click reveals dialogue response with correct tag prefix and slide-in.
  - Hover / focus / active states animate smoothly (no jank at 0.15s).
  - Mock Skip button in the footer shares visual weight with the inquiry panel.
  - 375px width — tap targets ≥44×44, no horizontal scroll.

### Live patch (Deliverable 2)
- `cd ~/Quimbot/cloze-reader && npm run dev` (= `python -m http.server 8000`), open `http://localhost:8000`.
- Start a passage → click a blank's chat icon → modal opens with title `INQUIRE · word #N`.
- Click each of the 4 skill checks in turn; confirm:
  - Optimistic `consulted` state applies immediately.
  - AI response arrives as a `.dialogue-response` row with matching `[TAG]` prefix.
  - `getSuggestedQuestionsForBlank` returns `used: true` on subsequent reopen — strikethrough persists per-blank.
- Close (ESC) + reopen modal → message history restores (existing behavior — verify no regression from the `addMessageToChat` signature change).
- Switch to a different blank → all 4 skill checks reset (correct per-blank scoping).
- Tab through modal → focus ring visible on every choice + close button.
- Force a wrong answer to surface footer Skip → confirm it still styles correctly and shares visual language with the inquiry panel.
- Resize to 375px → choices remain tappable, no overflow.
- If Playwright tests exist (check `package.json` scripts), run `npm test` to verify no regression. The Explore report flagged Playwright as a devDep but no test script was visible — check before running.

## Out of scope (deferred, document only)

- Audio (page-flip / dice-roll SFX) — would add asset pipeline.
- Difficulty pills (`[GRAMMAR · Easy/Med/Hard]`) — interesting but needs telemetry to set difficulty meaningfully.
- Themed chat-icon triggers next to each blank (small `?` → small `⚜` ornament) — adjacent, but not "query options."
- Renaming "Cluemaster" sender → "Loremaster" for narrative consistency — single string change in `chatInterface.js:269`, easy follow-up if user wants it.
