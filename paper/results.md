# Falsifiable Reliability for Clinical Extraction: Mondrian Conformal Risk Control and Out-of-Distribution Transfer to Spanish Clinical Coding

**Artifact role:** `FP-03` + `FP-04` results, analysis, framing, and verified number traceability matrix (paired with `paper/methods.md` and compiled in `paper/paper.tex`).

**Guardrails enforced:** strict separation of `ocr-noise-perplexity-v2` vs legacy `structure-damage-v1` numbers; strict separation of `37,724`-field combined vs `18,918`-field degraded-only evaluations; zero claim of real-text discharge-summary extraction validity, clinical harm-weight validation, empirical clinical reviewer accuracy, or local `7B` / EU AI Act parity.

---

## Abstract

Clinical large language model (LLM) extraction pipelines routinely report marginal aggregate scores paired with uncalibrated heuristic confidence estimates, hiding silent failures under document corruption and domain shift. We study selective clinical automation with finite-sample error bounds across two regimes: a bilingual (Spanish/English) synthetic discharge benchmark (`620` Synthea patients, `4` FHIR R4B resources, `7` seeded degradation classes, plus a quantified surface realism gap against real prose) and real-text out-of-distribution (OOD) diagnosis coding over `250` Spanish `CodiEsp` case reports against `CIE-10-ES` 2026 (`74,260` codes). We couple schema- and span-grounded extraction repair with **Mondrian Conformal Risk Control (CRC)** over observable quality and field-criticality strata using decoupled error budgets, a `2020<->2026` retired-code crosswalk, hybrid BM25-plus-dense `CIE-10-ES` retrieval with constrained batched LLM selection, a domain-agnostic uncertainty scorer, disjoint `150`-note OOD recalibration, and online per-stratum Adaptive Conformal Inference (ACI). Under seeded degradations (`ocr-noise-perplexity-v2` default), bounded schema repair lifts `dev` Macro F1 from `46.1%` to `79.9%`, and Mondrian CRC with decoupled budgets (`alpha_crit = 0.0075`, `alpha_non = 0.10`, assuming `e_r = 0`) holds degraded critical-field miss at `1.54%` at `42.9%` review (`1.46%` at `37.1%` review under legacy `structure-damage-v1`; `0.8%` at `39.2%` field review on sealed `golden`), whereas global thresholding collapses `low/critical` coverage to `67.8%–75.1%` across combined clean/degraded fields. On `CodiEsp dev`, our formatting-cued synthetic scorer fails (`0.445` AUC, `20.24%` static coverage); hybrid contextual coding plus partial grounding doubles exact micro F1 (`20.0% -> 40.8%`, `+20.79 pp`), OOD scoring plus `150`-note disjoint recalibration lifts AUC to `0.895` (`0.730` coded-only), and Mondrian CRC restores `91.43%` coverage at `71.6%` review (`63.3%` coded-only), while per-stratum ACI tracks `90.4%` coverage across five epochs. We document negative controls—a 4-bit `Qwen2.5-7B` local baseline failing error budgets (`303/400` clean and `129/400` degraded valid; `61.7%/94.0%` critical miss), `18.9%–19.6%` uncached extraction span drift, analytical reviewer-error sensitivity (`e_r in {0.02, 0.05}`), and an LLM proxy harm-weight audit (`QWK = 0.669`)—and release the offline suite.

---

## 1. Introduction

Extracting structured clinical records (`Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance`) and clinical classification codes from hospital narratives requires calibrated uncertainty rather than high average accuracy alone. Missing an allergy substance, misreading a dose or negation cue, or emitting an ungrounded diagnosis code poses acute safety risk relative to narrative boilerplate differences. Yet standard clinical LLM pipelines exhibit two structural reliability blind spots. First, **marginal guarantees hide concentrated failures**: tuning one threshold across pooled fields satisfies average targets while under-covering degraded notes and high-harm clinical fields. Second, **heuristic and format-cued confidence collapses out-of-distribution (OOD)**: probability models calibrated on synthetic templates latch onto surface formatting cues that disappear in heterogeneous real-world Spanish case prose.

We pair a **controlled bilingual (ES/EN) synthetic discharge testbed** (`620` Synthea patients partitioned disjointly into `200 dev / 300 calibration / 60 golden / 60 pool`, `7` seeded degradation classes, and a quantified surface-realism audit against real prose) with **real-text OOD diagnosis coding** on `250` Spanish `CodiEsp` case reports mapped to `CIE-10-ES` 2026 (`74,260` codes). Schema failures are never dropped: predictions must pass Pydantic and FHIR R4B validation with deterministically resolved verbatim `[start:end]` evidence spans, and unverified or shift-affected spans escalate explicitly to human review.

We make four concrete contributions:

1. **Controlled bilingual extraction benchmark and realism audit:** We construct paired clean/degraded ES/EN notes with explicit `negated`, `absent`, `conflict_present`, and `present_unreadable` gold states, plus a quantitative surface-realism diagnostic (`Table 1`) measuring distance between synthetic templates (`125` tokens), prose-rendered variants (`116` tokens), and real `CodiEsp` reports (`334` median tokens).
2. **Observable Mondrian CRC and blind-spot auditing:** Conditioning strictly on observable quality and field criticality (`{high, low} x {critical, non_critical}`), decoupled budgets (`alpha_crit = 0.0075`, `alpha_non = 0.10`) hold degraded critical-field miss at `1.54%` (`42.9%` review under `ocr-noise-perplexity-v2`; `1.46% / 37.1%` under legacy `structure-damage-v1`; `0.8%` on sealed `golden`) while cutting review `31.0–31.5 pp` versus uniform CRC (`Figure 2`). Per-class auditing (`Figure 3`) exposes residual token-level blind spots (`capture`, `lexical`, `encoding`, `negation`) hidden inside pooled strata.
3. **OOD coding transfer, domain-agnostic scoring, and per-stratum ACI:** Mention-level partial grounding (`100%` schema validity), a `2020<->2026` crosswalk (`217/217` retired labels recovered), context-expanded BM25+dense pooling, and batched constrained LLM selection double `CodiEsp dev` exact micro F1 (`20.0% -> 40.8%`, `Table 3`). Replacing format-cued scoring (`0.445` AUC) with `12`-feature retrieval/consistency uncertainty scoring (`coder-v2`) refitted on `150` disjoint training notes lifts AUC to `0.895` (`0.730` coded-only) and restores `91.43%` coverage at `71.6%` review (`63.3%` coded-only), while per-stratum ACI recovers target coverage online (`90.4%` at `70.3%` review in 5 epochs, `Table 4`, `Figure 4`).
4. **Honest negative controls and offline reproducibility:** We document where deployment assumptions break—a local 4-bit `7B` model failing clean (`61.7%`) and degraded (`94.0%`) critical-miss bounds (`54.0%` valid), uncached `N=3` span drift (`18.9%–19.6%`), coverage sensitivity under imperfect reviewers (`e_r in {0.02, 0.05}`), and an LLM proxy harm-weight audit (`QWK = 0.669`, `Table 5`)—and release the replayable evaluation suite.

---

## 5. Results & Analysis

> **Proxy-provenance & denominator discipline:** Following §3.3 of `paper/methods.md`, synthetic results explicitly separate the template-free `ocr-noise-perplexity-v2` gate (cutoff `0.8881`, `Benchmark v1.0` & `/tmp/fp04-*`) from the legacy December F3 `structure-damage-v1` gate (cutoff `0.8400`, frozen F3 ablation & `golden` read), and distinguish `37,724`-field combined clean+degraded conformal runs (`ablation.json`) from `18,918`-field degraded-only Pareto sweeps (`pareto.json`). All conformal coverage numbers use $e_r = 0$ by default unless noted.

### 5.1 Synthetic Surface Realism, Extraction Repair, Mondrian CRC, and Golden Read

#### Surface Realism Gap (`Table 1`)

Comparing `n=200` randomly sampled `CodiEsp background` case reports against `n=200` `dev` notes clarifies both synthetic gains and remaining structural distance (`data/realism-gap-metrics.json`, `docs/10-realism-gap.md`). Pre-fix synthetic exports were inflated JSON dumps (`796` median tokens, `95.5%` bullet lines, `124.6` six-digit codes/1k, `0.17` TTR-100). `FC-13/14` template rendering eliminated code leakage (`0.0/1k`) and raised lexical diversity (`0.62`), yet stayed short (`125` tokens, `70.5%` bullets, `0.0%` notes with a `>=40`-token line) with English pharmacy cues (`34.0/1k`). The declared `V2-08` AEMPS/CIMA prose renderer eliminates bullet lines (`0.0%`), introduces real paragraph flow (`80.5%` of notes contain a `>=40`-token line; `3.74` sentence ends/100 tokens vs `4.19` in `CodiEsp`), and removes English pharmacy strings (`0.0/1k`), while remaining **`2.9x` shorter** (`116` vs `334` median tokens) with zero lab values (`0.0` vs `12.2/1k`). Synthetic extraction evaluations therefore establish corruption-resilience mechanics rather than full clinical-prose parity.

**Table 1: Surface realism gap between synthetic discharge notes (`n=200` `dev`) and real Spanish clinical prose (`n=200` `CodiEsp background`).**

| Surface Metric | CodiEsp real (`n=200`) | Synth. pre-fix (`n=200`) | Synth. `FC-13/14` (`n=200`) | Synth. `V2-08` prose (`n=200`) |
|---|---:|---:|---:|---:|
| Median tokens `[IQR]` | `334 [224–497]` | `796 [460–1241]` | `125 [86–172]` | `116 [86–157]` |
| Median tokens / non-empty line | `88.7` | `6.0` | `5.8` | `25.8` |
| Notes with a `>= 40`-token line | `98.5%` | `0.0%` | `0.0%` | `80.5%` |
| Sentence ends / 100 tok | `4.19` | `0.00` | `0.00` | `3.74` |
| Bullet-like lines | `8.5%` | `95.5%` | `70.5%` | `0.0%` |
| Vocabulary richness (TTR-100) | `0.73` (`n=185`) | `0.17` (`n=178`) | `0.62` (`n=79`) | `0.63` (`n=66`) |
| `>=6`-digit codes / 1k tok | `0.20` | `124.6` | `0.0` | `0.0` |
| Negation cues / 1k (raw / masked) | `12.9` (`91.5%` notes) | `0.0` | `8.8 / 0.0` | `9.5 / 0.0` |
| Measurements / 1k tok | `12.2` | `34.9` | `31.1` | `0.0` |
| English pharmacy cues / 1k | `0.0` | `40.2` | `34.0` | `0.0` |
| Clinical abbrev. / 1k tok | `1.9` | `0.5` | `2.9` | `3.2` |

#### Bounded Extraction Repair and Baseline Progression (`Table 2`)

Under `Benchmark v1.0` (`dev`, `400` patient-paired ES/EN notes, `1,000` clustered doc bootstraps, `ocr-noise-perplexity-v2`), clean notes saturate near `99.8%` Macro F1 across `B1`–`B3` (`0/15,762` unsupported claims). Under seeded corruptions, zero-shot `B1` fails schema validation on `223/400` documents (`46.1%` Macro F1, `30.1%` coverage, `76.6%` critical miss). Adding bounded schema/grounding repair (`B2`, up to `2` retries; `1,069` calls across `800` variants, `181` recovered, `43/400` still failing) adds `+33.8 pp` Macro F1 (`79.9%` [77.8–81.6]), `+44.6 pp` coverage (`74.7%`), and `-40.5 pp` critical miss (`36.1%` [33.0–39.5]), leaving `5.1%` unsupported claims (`636/12,561`) and `64.9%` [60.8–68.7] negation accuracy (`ES 76.9%` F1 / `46.7%` miss vs `EN 82.6%` / `25.9%`). Harm-weight sensitivity confirms invariant ordering (`28.5%` clinical `5/3/1`, `26.4%` flat `1/1/1`, `30.9%` `10/3/1`). On clean `V2-08` prose (`400` clean notes, `401` calls), Macro F1 holds at `99.9%` (`0.0%` miss, `3.0%` review, `EUR 0.00122/variant`, `4.66 s/doc`), compared against V1's pooled `800`-variant cost of `EUR 0.00155/variant` (`EUR 1.241 / 800`, or `EUR 0.00310 / 16.86 s` per paired `dev` patient-doc across clean+degraded variants). Layering uniform `alpha = 0.10` Mondrian CRC (`B3`) raises degraded coverage another `+13.4 pp` (`88.1%` [86.3–89.7]) and drops critical miss `-20.1 pp` (`16.0%` [14.1–17.9]) at `33.6%` degraded review (`1.6%` clean review; combined `37,724`-field strata coverages: `97.9 / 97.3 / 90.5 / 90.0%`).

#### Global vs. Mondrian Ablation, Decoupled Budgets, and Sealed `golden` (`Table 2`, `Figure 2`)

Across `37,724` combined `dev` fields (`clean + degraded`) calibrated on `60,478` `calibration` fields (`calibrated-lr-v1`, 5-fold OOF AUC `0.938` / Brier `0.042` under `ocr-noise-perplexity-v2`; `0.921` / `0.044` under legacy `structure-damage-v1`) at uniform `alpha = 0.10`:
- **Global CRC fails in the tail:** Pooling strata hits marginal targets (`88.8%–89.5%`) by setting a high cutoff that sends **`0.0%`** of `low/critical` fields to review, collapsing `low/critical` coverage across the `37,724`-field population to **`75.1%`** (`n=8,307`, `ocr-noise-perplexity-v2`) and **`67.8%`** (`n=4,431`, `structure-damage-v1`), alongside `low/non_critical` failures (`83.4%` and `84.7%`).
- **Mondrian CRC locks stratum guarantees:** Conditioning thresholds by `{high, low} x {critical, non_critical}` holds all four combined strata near or above `90%` (`97.9/97.3/90.5/89.1%` under `ocr-noise-perplexity-v2`; `93.2/93.9/89.0/88.7%` under `structure-damage-v1`), with `low/critical` stratum review (`15.5%` and `21.4%`) matching the label-aware oracle minimum (`max(0, err - alpha) = 14.9%` and `22.2%`) within `1 pp`.
- **Decoupled budgets dominate on degraded-only fields (`18,918` fields, `Figure 2`):** Reaching `<=2%` critical miss uniformly forces heavy non-critical review (`74.4%` under `ocr-noise-v2`, `68.1%` under `struct-v1`). Fixing `alpha_non = 0.10` and setting `alpha_crit = 0.0075` hits **`1.54%` (`74/4,800`)** degraded critical miss at **`42.9%` (`8,118/18,918`)** degraded review (`-31.5 pp` vs uniform `74.4%`; heuristic-v1 requires `59.9%` at `1.58%`) under `ocr-noise-perplexity-v2`, and **`1.46%` (`70/4,800`)** miss at **`37.1%` (`7,028/18,918`)** degraded review (`-31.0 pp` vs uniform `68.1%`; `26.8%` combined review across `37,724` fields) under legacy `structure-damage-v1`.

**Once-only sealed `golden` read (`60` patients, `120` notes, `240` variants, frozen `structure-damage-v1`, `EUR 0.9078`, `93.8%` valid).** Unsealing `golden` once without post-hoc tuning lowers degraded critical miss from `42.7%` (`610/1,427`, `77.4%` Macro F1) down to **`0.8%` (`11/1,427`)** at **`39.2%` (`2,228/5,682`)** degraded field review (`100.0%` note escalation; `0.4%` combined miss). Per-stratum degraded coverage holds `99.1%` (`h/c`), `99.1%` (`l/c`), and `89.5%` (`l/n`), with one honest failure mode: **`high/non_critical` degraded reaches `80.5%` (`71.5–87.8%`)** at `0%` review under the frozen threshold (`1.0000`).

**Table 2: Synthetic `dev` extraction (`B1`–`B3`), combined-population (`37,724`-field) conformal ablation, degraded-only (`18,918`-field) decoupled Pareto targets, and once-only `golden` evaluation ($e_r = 0$ default; proxy regimes explicitly separated).**

| Policy / Stage | Population & Proxy | Clean (F1 / Cov / CritMiss / Rev) | Degraded / Stratum Performance | Key Finding / Highlight |
|---|---|---|---|---|
| `B1` Zero-shot (1 call) | `dev` pair (`400`, `ocr-v2`) | `99.7 / 99.7 / 0.1 / 0.0%` | `46.1 / 30.1 / 76.6 / 0.0%` (`dev deg`) | `223/400` schema fails |
| `B2` + Bounded repair | `dev` pair (`400`, `ocr-v2`) | `99.8 / 99.8 / 0.0 / 0.0%` | `79.9 / 74.7 / 36.1 / 0.0%` (`dev deg`) | `43/400` fails; `5.1%` unsupp. |
| `B3` + Heuristic Mondrian (`a=0.10`) | `dev` pair + `37.7k` (`ocr-v2`) | `99.8 / 99.8 / 0.0 / 1.6%` | `79.9 / 88.1 / 16.0 / 33.6%` (`dev deg`) | Combined strata `97.9/97.3/90.5/90.0%` |
| `V2-08` Clean Prose Mirror | `dev-prose` (`400` clean) | `99.9 / 99.9 / 0.0 / 3.0%` | — | `EUR 0.00122/var` vs `0.00155` pooled V1 |
| `calibrated` Global (`a=0.10`) | Combined `37,724` flds (`ocr-v2`) | `0.938` cal OOF AUC | `l/c` cov **`75.1% FAIL`**, `l/n` **`83.4% FAIL`** | Pooled rev `1.5%`, `l/c` rev `0.0%` |
| `calibrated` Mondrian (`a=0.10`) | Combined `37,724` flds (`ocr-v2`) | `0.938` cal OOF AUC | `l/c` `90.5%`, `l/n` `89.1%`, pooled `6.7%` rev | `l/c` stratum rev `15.5%` (oracle `14.9%`) |
| Decoupled (`a_c=0.0075, a_n=0.10`) | `dev deg` `18,918` flds (`ocr-v2`) | — | Crit miss **`1.54%`**, deg rev **`42.9%`** | `-31.5 pp` rev vs uniform (`74.4%`) |
| `calibrated` Global (`a=0.10`) | Combined `37,724` flds (`struct-v1`) | `0.921` cal OOF AUC | `l/c` cov **`67.8% FAIL`**, `l/n` **`84.7% FAIL`** | Pooled rev `2.3%`, `l/c` rev `0.0%` |
| `calibrated` Mondrian (`a=0.10`) | Combined `37,724` flds (`struct-v1`) | `0.921` cal OOF AUC | `l/c` `89.0%`, `l/n` `88.7%`, pooled `5.2%` rev | `l/c` stratum rev `21.4%` (oracle `22.2%`) |
| Decoupled (`0.0075/0.10`) | `dev deg` `18,918` flds (`struct-v1`) | — | Crit miss **`1.46%`**, deg rev **`37.1%`** | `-31.0 pp` rev vs uniform (`68.1%`) |
| Frozen `golden` (`0.0075/0.10`) | `golden` (`60` pts, `struct-v1`) | `98.8 / — / 0.0 / 17.2%` | Deg `77.4` F1 / **`0.8%`** miss / **`39.2%`** rev | `h/c 99.1%, l/c 99.1%,` **`h/n 80.5%`** |

#### Per-Degradation Class Blind Spots (`Figure 3`)

Inspecting `alpha = 0.10` (`heuristic-v1`, `dev degraded`) per seeded corruption class shows that observable Mondrian strata (`88.7%–97.9%`) conceal four token-level weak classes below the `85%` coverage floor under **both** quality proxies:
- Under `structure-damage-v1`: structural edits pass (`structural_loss 85.2%`, `layout 85.5%`, `redundancy_conflict 85.6%`), while `capture 37.6%`, `encoding 50.7%`, `lexical 62.0%`, and `negation 75.3%` fail.
- Under `ocr-noise-perplexity-v2`: `capture 51.4% [48.2–54.7]`, `lexical 65.3% [58.4–71.8]`, `encoding 76.9% [71.9–81.6]`, and `negation 83.0% [80.0–86.0]` still fail, whereas structural classes hold (`layout 86.9%`, `structural_loss 87.1%`, `redundancy_conflict 87.8%`).

---

### 5.2 Real-Text OOD Coding on `CodiEsp` (`Table 3`)

Oracle-span experiments (`FR-02`) show lexical coding saturating at `29.8% dev` / `30.0% test` (`-6.0 / -5.8 pp` below ES synthetic), worsened by `8.1%` code retirement (`217/2,677` retired 2020 labels). End-to-end V1 (`FR-14`) fails `27/250` docs (`223` valid, `2,796` mentions) and scores `20.0%` (`20.02%`) exact micro F1 (`23.9%` 3-char block). Two aligned V2 ablations isolate the gains (`Table 3`):
- **`V2-01` over V1 mentions (`2,796` mentions):** Crosswalk resolves `217/217` retired gold instances (`91.9% -> 100%` coverage). Context-expanded union retrieval lifts recall@20 from `40.7%` to **`57.7%`** (`63.8%@50`), and batched constrained LLM selection reaches **`38.1%`** exact micro F1 (`+18.10 pp [+16.06, +20.11]` vs V1; `42.1%` 3-char).
- **`V2-02 + V2-01` (`250/250` valid docs, `3,184` mentions):** Partial grounding drops `52` ungrounded mentions while keeping all `250` notes valid (`57.0%@20` union recall, `63.6%@50`, mean `34.2` candidates). Batched LLM selection emits `1,813` valid codes (`1,272 null + 99` rejected invalid = `1,371` abstentions, `43.1%`), reaching **`40.8%` (`40.81%`) exact micro F1** (**`+20.79 pp [+18.82, +22.72]` vs V1**, `p = 0.0000`; **`+19.01 pp` vs V2-base `21.8%`**; macro F1 `36.6%`, 3-char **`45.4%`**). Note on inference cost accounting: V1's Python lexical reranker costs `EUR 0.00`; `EUR 0.00149/doc` (`1,068 ms/doc`, `221` live + `29` cached calls) measured `V2-01` LLM reranking on V1's `2,796` mentions, while V2 end-to-end's `EUR 0.00026/doc` (`228 ms/doc`) reflects `38` live + `212` cache-hit calls (`84.8%` cached).

**Table 3: Real-text `CodiEsp dev` (`250` case reports, `2,677` gold codes) end-to-end coding ablation (`2,000` paired doc bootstraps, `seed = 20260101`).**

| Pipeline / Extraction Base | Retriever | Reranker | Xwalk | Ment.@1 | Micro P | Micro R | Exact Micro F1 ($\Delta$ vs V1 / $\Delta$ vs V2b) | Macro F1 | 3-Char F1 |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| V1 `FR-14` (`223/250` valid, `2,796` m.) | BM25 | Lexical | No | `20.2%` | `21.7%` | `18.6%` | `20.0%` (ref. / —) | `17.6%` | `23.9%` |
| V1 + `V2-01` offline (+CE) | Hybrid RRF | CE + lex | Yes | `22.3%` | `22.2%` | `21.5%` | `21.9%` (`+1.85` / —) | `19.6%` | — |
| V1 + `V2-01` batched LLM | Hybrid RRF | LLM sel. | Yes | `30.0%` | `56.6%` | `28.7%` | `38.1%` (`+18.10` / —) | `33.8%` | `42.1%` |
| V2 (`V2-02` `250/250`, `3,184` m.) base | BM25 | Lexical | No | `20.4%` | `22.0%` | `21.6%` | `21.8%` (`+1.78` / ref.) | `19.8%` | — |
| V2 + Crosswalk only | BM25 | Lexical | Yes | `20.4%` | `23.5%` | `23.0%` | `23.3%` (`+3.25` / `+1.47 pp`) | `21.3%` | — |
| V2 + Hybrid RRF (`w=0.8`) + Xwalk | Hybrid RRF | Lexical | Yes | `22.0%` | `22.0%` | `24.4%` | `23.1%` (`+3.12` / `+1.34 pp`) | `21.5%` | — |
| V2 + ONNX Cross-Encoder | Hybrid RRF | CE + lex | Yes | `22.2%` | `22.2%` | `24.6%` | `23.3%` (`+3.33` / `+1.55 pp`) | `21.8%` | — |
| **V2 End-to-End (`V2-02 + V2-01`)** | Hybrid RRF | **LLM sel.** | Yes | **`29.5%`** | **`55.5%`** | **`32.3%`** | **`40.8%` (`+20.79` / `+19.01 pp`)** | **`36.6%`** | **`45.4%`** |

---

### 5.3 OOD Confidence Collapse, Recalibration & Per-Stratum ACI (`Table 4`, `Figure 4`)

Evaluated on `CodiEsp dev`, synthetic `calibrated-lr-v1` (which depends on surface noise cues absent on real prose) collapses from `0.921–0.938` AUC in-domain to **`0.445` AUC / `0.755` Brier / `3.336` log loss**, routing `0.07%` (`2/2,796`) of mentions to review and collapsing coverage to **`20.24%` (`79.76%` miss)** unless forced to V1's `100%` manual fail-safe. Domain-agnostic `coder-v2` (synthetic 5-fold OOF AUC `0.872` / Brier `0.144`) transfers zero-shot at **`0.693` AUC / `0.202` Brier / `0.708` log loss** (`0.648 / 0.288 / 1.006` coded-only) and rises with `150` disjoint `CodiEsp train` notes (`V2-04`, train OOF AUC `0.884`) to **`0.895` AUC / `0.119` Brier / `0.346` log loss** (`+0.450` AUC; `0.730 / 0.209 / 0.607` on `1,813` coded mentions).

Mondrian CRC (`Figure 4`) at `alpha = 0.10` restores **`91.43%` coverage** (`8.57%` miss) at **`71.6%` review** (`h/c 91.3%` @ `72.4%` rev, `l/c 92.6%` @ `64.9%` rev) and reaches `<=2%` miss at `alpha = 0.025` (**`1.92%`** @ `89.0%` rev). On the `1,813` LLM-coded mentions alone (with `1,371` abstentions routed separately), coded-only Mondrian CRC achieves **`91.29%` coverage at `63.3%` review** (`1.38%` miss at `89.6%` under `alpha = 0.025`), while the deployed all-mention cutoff yields `50.1%` review (`49.9%` auto-accept at `69.8%` auto-accepted precision, `632/905`, `84.94%` coverage). Reviewer-error sensitivity (`e_r = 0.02 / 0.05`) preserves empirical coverage (`90.99% / 90.82%`) via higher escalation (`73.6% / 78.6%`). Online without `train` refit, V2 per-stratum ACI (`gamma = 0.02`, bounds `[0.001, 0.999]`, `10%` audit) reaches **`90.4%` coverage at `70.3%` review (PASS)** over 5 epochs (`h/c 90.1%`, `l/c 92.7%`; 1-epoch `h/c 89.9%`), whereas V1 single-budget 1-epoch fails (`89.8% FAIL`, `45.7%` rev).

**Table 4: `CodiEsp dev` OOD scorer discrimination, Mondrian CRC (`e_r in {0, 0.02, 0.05}`), coded-only conditioning, and online ACI (`250` case reports).**

| Method / Regime | Scope (`N`) | AUC / Brier / LogLoss | Review Vol. | Coverage | Crit. Miss |
|---|---|---|---:|---:|---:|
| V1 Static (`calibrated-lr-v1`, `a=0.10`) | `2,796` (`79.8%` err) | `0.445 / 0.755 / 3.336` | `0.07%` | **`20.24% FAIL`** | `79.76%` |
| V1 Fail-Safe (`no OOD fit`) | `2,796` mentions | — | `100.0%` | `100.00%` | `0.00%` |
| `V2-03` Zero-Shot (`coder-v2`, synth fit) | `3,184` (`1,813` coded) | `0.693 / 0.202 / 0.708` (`0.648 / 0.288 / 1.006`) | — | — | — |
| `V2-04` Recalibrated (`150` train, `a=0.10, e_r=0`) | `3,184` all mentions | **`0.895 / 0.119 / 0.346`** | **`71.6%`** | **`91.43%`** | `8.57%` |
| `V2-04` Target `<=2%` miss (`a=0.025, e_r=0`) | `3,184` all mentions | `0.895 / 0.119 / 0.346` | `89.0%` | `98.08%` | **`1.92%`** |
| `V2-04` Coded-Only Deployed (`a=0.10, 69.8%` acc P) | `1,813` coded (`48.2%` err) | `0.730 / 0.209 / 0.607` | `50.1%` | `84.94%` | `15.06%` |
| `V2-04` Coded-Only Mondrian (`a=0.10 / 0.025`) | `1,813` coded mentions | `0.730 / 0.209 / 0.607` | **`63.3%`** / `89.6%` | **`91.29%`** / `98.62%` | `8.71%` / **`1.38%`** |
| `V2-04` Reviewer Error (`e_r=0.02 / 0.05, a=0.10`) | `3,184` all mentions | `0.895 / 0.119 / 0.346` | `73.6% / 78.6%` | `90.99% / 90.82%` | `9.01% / 9.18%` |
| V1 Single-Budget ACI (`1` ep / `5` ep) | `2,796` stream | online | `45.7% / 87.0%` | `89.8% FAIL / 98.4%` | — |
| V2 Per-Stratum ACI (`1` ep / `5` ep) | `3,184` stream | online | `70.8% /` **`70.3%`** | `90.4% (h/c 89.9%) /` **`90.4% PASS`** | — |

---

### 5.4 Negative Controls and Methodological Audits (`Table 5`)

- **Local 4-bit `7B` capability floor (`docs/14-local-model.md`, `local_vs_frontier.json`).** Serving `Qwen2.5-7B-Instruct-AWQ` via `vLLM` on Colab Pro A100 40 GB (`EUR 1.50/h` amortised wall time—never an on-premise claim) produces **`432/800 (54.0%)`** valid outputs (**`303/400 = 75.8%`** clean, **`129/400 = 32.3%`** degraded) versus `757/800 (94.6%)` for `deepseek/deepseek-flash`. Clean critical miss jumps from `0.0%` to **`61.7%`** (`59.6%` Macro F1; `3.4%` unsupported claims; `52/400 = 13.0%` grounding schema fails), degraded critical miss reaches **`94.0%`** (`23.5%` Macro F1; `14.1%` unsupported; `112/400 = 28.0%` grounding fails), and amortised GPU cost (`EUR 0.9345`, `EUR 0.00117/variant`) nears the frontier ledger (`EUR 1.2411`, `EUR 0.00155/variant`) while running **`4.5x` slower** (`34.78 s` p50 / `98.20 s` p95 doc latency pooled across `800` variants vs `7.80 s / 22.93 s` pooled across `760` live frontier variants; call p50 `21.76 s` vs `6.45 s`; `113.9` vs `319.0 tok/s`).
- **Uncached `N=3` provider nondeterminism (`docs/11-provider-noise.md`).** Over `50` paired `dev` notes repeated three times uncached (`temperature = 0.0`, `mistral/mistral-medium-latest`), clean Macro F1 spreads `5.0 pp` (`78.0% +- 2.7 pp` SD; `9/48` byte-identical; `402/2,051 = 19.6%` span drift) and degraded Macro F1 spreads `6.6 pp` (`53.6% +- 3.4 pp` SD; `3/34` byte-identical; `209/1,107 = 18.9%` span drift; `6.2 pp / 3.1 pp` SD excluding `4` HTTP `402` errors in run 3).
- **Harm-weight blind audit (`docs/16`, `18`).** Blind `deepseek/deepseek-chat` review of `40/44` instantiated fields yields `0.600 (24/40)` agreement and **`QWK = 0.669`**; all four proposed shifts (`Patient.birthDate`, `Condition.onsetDateTime` `imp->ctx`; `Condition.code` `crit->imp`; `MedicationRequest.medicationCodeableConcept` `imp->crit`) remain unapplied pending clinical coder review.

**Table 5: Negative controls and variance audits on `dev` (`432/800` valid local 7B vs `757/800` frontier API; `N=3` uncached drift). Document p50/p95 latencies are pooled across variants.**

| Experiment / Model | Variant / Sample | Valid Docs | Macro F1 (Mean+-SD) | Crit. Miss | Unsupp. / Grounding Fail | Cost (`EUR/var`) | Doc Latency (`p50 / p95 s`, pooled) |
|---|---|---:|---:|---:|---:|---:|---:|
| Frontier (`deepseek-flash`) | Clean (`n=400`) | `400/400 (100.0%)` | `99.8%` | `0.0%` | `0.0%` / `0` (`0%`) fail | `0.00155` | `7.80 / 22.93` |
| Frontier (`deepseek-flash`) | Degraded (`n=400`) | `357/400 (89.3%)` | `79.9%` | `36.1%` | `5.1%` / `26` (`6.5%`) fail | (`1.241` total) | `7.80 / 22.93` |
| Local `Qwen2.5-7B-AWQ` (A100) | Clean (`n=400`) | **`303/400 (75.8%)`** | **`59.6%`** | **`61.7%`** | `3.4%` / `52` (`13.0%`) fail | `0.00117` | **`34.78 / 98.20`** (`call 21.8`) |
| Local `Qwen2.5-7B-AWQ` (A100) | Degraded (`n=400`) | **`129/400 (32.3%)`** | **`23.5%`** | **`94.0%`** | `14.1%` / `112` (`28.0%`) fail | (`0.935` @ `1.50/h`) | **`34.78 / 98.20`** |
| Uncached `N=3` (`mistral-med`) | Clean (`50 x 3`) | `48–49 / 50` | `78.0% +- 2.7 pp` | — | `19.6%` (`402/2,051`) span | — | `1.1–1.2 s/call` (`9/48` exact) |
| Uncached `N=3` (`mistral-med`) | Degraded (`50 x 3`) | `35–42 / 50` | `53.6% +- 3.4 pp` | — | `18.9%` (`209/1,107`) span | — | (`3/34` exact) |

---

## 6. Related Work

**Clinical Extraction & Spanish Diagnosis Coding.** `CodiEsp` at CLEF eHealth 2020 established Spanish clinical case coding into `CIE-10-ES`; modern pipelines pair BM25 and dense multilingual encoders via Reciprocal Rank Fusion with LLM reranking. We claim zero task novelty over `CodiEsp`, treating it strictly as an unmodified real-text OOD testbed (mapped to 2026 codes) for selective risk control.

**Conformal Risk Control & Group-Conditional Shift.** Split conformal prediction and Conformal Risk Control (Angelopoulos et al., 2024) provide distribution-free finite-sample error bounds, while Adaptive Conformal Inference (Gibbs & Candes, 2021) tracks online shift. Extending these methods, we stratify strictly on observable note quality and harm tiers, decouple critical/non-critical tolerances, incorporate analytical reviewer errors $e_r$, and maintain per-stratum ACI feedback loops.

**Selective Prediction & Synthetic Realism.** Prior work highlights structural divergences between Synthea notes and hospital charts as well as OOD failure of uncalibrated confidence estimators. We charge schema failures directly against conformal risk budgets, expose token-level degradation blind spots, and validate retrieval-consistency OOD recalibration.

---

## 7. Conclusion, Limitations & Ethics

**Conclusion:** Aggregate averages and global calibration hide concentrated clinical risks: corrupted notes break zero-shot schemas, global CRC collapses `low/critical` strata (`67.8%–75.1%`), and format-cued scoring collapses OOD (`0.445` AUC, `20.24%` coverage). Coupling span-grounded repair with observable decoupled Mondrian CRC preserves critical safety (`0.8%–1.54%` miss), while hybrid crosswalk coding + partial grounding double `CodiEsp` micro F1 (`20.0% -> 40.8%`) and `coder-v2` recalibration + per-stratum ACI restore `90.4%–91.4%` coverage.

**Limitations:** (1) Synthetic notes (`116–125` tokens) remain `2.9x` shorter than `CodiEsp` (`CodiEsp` evaluates coding only); (2) Coverage assumes `e_r = 0` plus analytical sensitivity (`0.02 / 0.05`); (3) Harm weights reflect an unapplied LLM proxy (`QWK = 0.669`), not clinicians; (4) All four token-level corruptions fail `85%` even under Mondrian gating, and `golden` `h/n` degraded hits `80.5%` at `0%` review; (5) Colab Pro A100 wall time (`EUR 1.50/h`) is rented cloud pricing, and local `7B` fails safety gates cleanly.

**Ethics Statement:** Synthetic data uses deterministic `tietai-synthea` (zero PHI); `CodiEsp` uses checksummed public CC-BY-4.0 case reports. Artifacts follow defensible risk-management engineering and never assert clinical certification or EU AI Act conformity assessment.

---

## Appendix A. Reproducibility & Traceability Matrix (`FP-03` Verification)

The `Benchmark v1.0` bundle distributes `1,739` JSON files (`1,743` total files) across `200` patient-disjoint `dev` cases. See `paper/paper.tex` Appendix A and the verification summary below (`ocr-noise-perplexity-v2` vs `structure-damage-v1`, `37,724` combined vs `18,918` degraded explicitly separated).

| Paper Location | Numbers Reported | Authoritative Source |
|---|---|---|
| **Tab 1** (`Realism Gap`) | `334 [224-497]` vs `796/125/116` tok; median tok/non-empty line `88.7/6.0/5.8/25.8`; notes w/ `>=40`-tok line `98.5%/0/0/80.5%`; `4.19/3.74` sent; `8.5/95.5/70.5/0.0%` bullets; `12.9/8.8/9.5` neg | `data/realism-gap-metrics.json`, `docs/10-realism-gap.md` |
| **Tab 2 / Fig 2** (`B1-B3`, `Ablation`, `Pareto`, `Golden`) | `B1–B3` (`evals/benchmark/v1.0/table.md`); `37,724`-fld combined ablation (`/tmp/fp04-ablation/ablation.json` & legacy `ablation.json`); `18,918`-fld degraded Pareto (`/tmp/fp04-pareto/pareto.json` & legacy `pareto.json`); `golden` (`docs/19-golden-results.md`); `V2-08` per-variant `EUR 0.00122` vs `0.00155` (`head-to-head.json`) | `evals/benchmark/v1.0/table.md`, `/tmp/fp04-*`, `docs/08`, `docs/19`, `docs/23` |
| **Fig 3** (`Per-Class Diagnostic`) | `struct-v1` vs `ocr-noise-v2` 7 classes & 4 combined strata | `conformal-llm-dev-v1/conformal.json`, `/tmp/fp04-conformal/conformal.json` |
| **Tab 3 / §5.2** (`CodiEsp Coding`) | `FR-02`, `V2-01` over `2,796` (`57.7%@20`, `38.1%`), `V2-02+V2-01` over `3,184` (`57.0%@20`, `21.8->40.8%`, `+20.79 vs V1` / `+19.01 vs V2b`), LLM rerank cost caveats (`221` live vs `38` live) | `docs/13`, `docs/20`, `docs/23`, `codiesp-hybrid-dev-v2/codiesp-hybrid.md`, `head-to-head.json` |
| **Tab 4 / Fig 4** (`OOD Scorer/CRC/ACI`) | V1 `0.445`, `V2-03` `0.693/0.708`, `V2-04` `0.895/0.346`, CRC `91.43%@71.6%`, coded `91.29%@63.3%`, deployed coded `69.8%` acc P (`632/905`), `e_r`, 1-/5-ep ACI | `docs/21`, `docs/22`, `docs/23`, `head-to-head.json` |
| **Tab 5 / §5.4** (`Negative Controls`) | `7B AWQ` `303/400 (75.8%)`, `129/400 (32.3%)`, `3.4%/14.1%` unsupp, `52/112` grounding fails, `21.76 s` call p50, `34.78/98.20 s` pooled doc; `N=3`; `QWK=0.669` | `local_vs_frontier.{json,md}`, `docs/14`, `docs/11`, `docs/18` |
