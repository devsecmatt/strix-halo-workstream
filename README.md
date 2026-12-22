# Strix Halo Local LLM

A complete, from-scratch system for running large local LLMs on an **AMD Ryzen
AI Max+ 395 ("Strix Halo") machine with 128 GB unified memory** (e.g. the
Framework Desktop): a llama.cpp **model router** serving multiple GGUF models
on one OpenAI-compatible endpoint, plus Open WebUI, LAN HTTPS, a metrics
dashboard, and the safety rails that keep the box responsive.

**Start at [RUNBOOK.md](RUNBOOK.md).** It is written to be handed to a human
*or an AI agent* and taken from a freshly installed Ubuntu machine to a fully
working system, end to end.

## What ships working

| Model | Size | Speed (measured) | Notes |
|---|---|---|---|
| `gemma-4-26b` (gemma-4-26B-A4B-it, UD-Q8_K_XL) | ~28 GiB | ~45 t/s | vision (mmproj) |
| `gpt-oss-120b` (UD-Q8_K_XL) | ~62 GiB | ~47 t/s | 5.1B-active MoE |

Appendix B of the runbook documents Mistral 5 Nano Preview
("NemoChonk 95B") as an **engine-gated** target: as of 2026-12-22 its
architecture is newer than any published Strix-Halo engine tag, so it ships
with a preset and budget but a hard "do not install yet" flag.

## Layout

```
RUNBOOK.md                        ← the whole installation guide
dashboard.py                      ← single-file metrics dashboard (stdlib only)
templates/
  models.ini                      ← router presets (placeholder-filled below)
  Caddyfile                       ← LAN HTTPS + internal CA + route map
  open-webui.env.example          ← WebUI config (secrets as placeholders)
  oom-guard.sh                    ← watchdog: unloads model under memory pressure
  oom-guard.service/.timer        ← systemd user units for the watchdog
  llm-dashboard.service           ← systemd user unit for the dashboard
```

Text files use placeholders — `__HOME__`, `__MACHINE_IP__`,
`__MACHINE_HOSTNAME__`, `<IMAGE-TAG>`, `<SNAPSHOT>` — substituted by `sed`
commands given inline in the runbook.

## The two rules that matter most

1. **The GPU borrows RAM up to a hard 116 GiB kernel cap.** Every model must
   fit weights + KV cache + drafter + buffers inside that, or the box
   freezes. The runbook's *Choosing models* section is the pre-flight check.
2. **Pin the engine image.** Model support depends on the llama.cpp fork
   build; upgrades are a deliberate, validated step, never a silent `latest`.
