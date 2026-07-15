# TV Speaker Attribution — who said every line, across 400 episodes

> **Case study.** An audio-ML pipeline that transcribed **~400 episodes (~10,000 minutes)** of a long-running animated series and attributed each line of dialogue to the specific character speaking it — achieving **~99.8% precision on assigned segments** through deliberately conservative decision logic. Client dataset and code are private under agreement; this page documents the approach and results.

## The problem

The client was building a research-grade dialogue database: every line labeled with the character who spoke it. Constraints that made this genuinely hard:

- **One voice actor plays six major characters** — acoustically near-identical voices that defeat naive matching
- **Precision over coverage** — the client explicitly preferred an honest `Unknown` to a wrong label
- **No LLM labeling** — attribution had to be justified acoustically, not guessed from dialogue content
- Animated speech: pitch-shifted voices, short utterances, overlapping speakers, music beds

## The pipeline

```
episode audio
  │
  ├─► transcription ──────── faster-whisper (word-level timestamps)
  ├─► diarization ─────────── pyannote 3.1 ("who spoke when")
  ├─► voice embeddings ────── ECAPA-TDNN + WavLM ensemble
  ├─► gallery matching ────── cosine similarity vs 2,100+ curated clips (~40 characters)
  │
  ├─► decision gates (all must pass, else → Unknown with a reason code)
  │      · margin gate: top-1 vs top-2 gap ≥ 0.08  (≥ 0.15 within the shared-voice-actor cluster)
  │      · duration gate: segments < 1.0 s never auto-assigned
  │      · prosody veto: pitch (F0) sanity check per character
  │      · catchphrase heuristics as supporting signal
  │
  ├─► per-character calibrated thresholds ── logistic regression + Platt scaling,
  │                                          fitted on the client's manual corrections
  └─► outputs ── compact JSON (client schema) · detailed JSON (top-3 + margins + reason codes)
                 · CSV aggregates · SRT subtitles
```

## Results

| Metric | Value |
|---|---|
| Precision on assigned segments (production version) | **~99.8%** |
| Coverage strategy | ~73% assigned-or-flagged Unknown by design — every Unknown carries a machine-readable reason code |
| Scale delivered | ~400 episodes, all outputs in 4 formats, ~253 MB final package |
| Iterations | 6 tracked versions (V6→V11), each tuned against the client's review feedback |

The defining design choice: **every rejection is explained**. Segments the system won't assign carry reason codes (margin too small, too short, prosody mismatch), giving the client's human reviewers a prioritized queue instead of silent errors.

## Stack

`Python` · `faster-whisper` · `pyannote 3.1` · `ECAPA-TDNN` · `WavLM` · `PyTorch / torchaudio` · `scikit-learn` · `librosa` · `RapidFuzz` · `AssemblyAI` · batch GPU runs on Kaggle

---

**Muhammad Maowiz Saleem** — [GitHub](https://github.com/maowiz) · [LinkedIn](https://linkedin.com/in/muhammad-maowiz-saleem) · maowizsaleem009@gmail.com
*Related work: [ULTON — offline voice assistant](https://github.com/maowiz/FYP-Project) · [cozy-studio — AI video production](https://github.com/maowiz/cozy-studio)*
