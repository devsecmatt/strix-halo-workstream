# Strix Halo Local LLM — from zero to serving

A complete, from-scratch runbook for running large local language models on an
**AMD Ryzen AI Max+ 395 ("Strix Halo") machine with 128 GB unified memory**
(e.g. Framework Desktop). It installs a llama.cpp **model router** that serves
multiple GGUF models on one OpenAI-compatible endpoint, with Open WebUI,
LAN HTTPS, a metrics dashboard, and the safety rails that keep the box alive.

Written so a person — **or an AI agent handed this file** — can take a freshly
installed Ubuntu machine to a working system. Every step is copy-pasteable after
substituting the placeholders below.

## Placeholders

| Token | Replace with | Example |
|---|---|---|
| `<MACHINE-IP>` | this machine's static LAN IP | `192.168.1.50` |
| `<MACHINE-HOSTNAME>` | its hostname | `strixbox` |
| `__HOME__` | home dir of the user running the stack | `/home/you` (templates are `sed`-filled below) |
| `<IMAGE-TAG>` | chosen engine build timestamp | `20261216T211841` |
| `<SNAPSHOT>` | HF cache snapshot hash (found after download) | `c099eb48…` |

## What you end up with

```
 browsers / clients ──HTTPS──► caddy-https (:80 :443)
                                 ├── /            open-webui-lan (127.0.0.1:3000)
                                 └── /dashboard/  llm-dashboard  (127.0.0.1:8090)

 apps / agents ──OpenAI API──► llm-router (127.0.0.1:8080, --models-max 1)
                                 └── loads ONE GGUF at a time from ~/.cache/llama.cpp
 oom-guard.timer ──every min──► unloads model if MemAvailable < 4 GiB
```

| Component | Port | Role |
|---|---|---|
| `llm-router` | 127.0.0.1:8080 | llama.cpp router: OpenAI-compatible `/v1`, one model resident |
| `open-webui-lan` | 127.0.0.1:3000 | chat UI |
| `caddy-https` | 80/443 | TLS terminator (internal CA), reverse proxy |
| `llm-dashboard` | 127.0.0.1:8090 | system + router metrics (user systemd service) |
| `oom-guard` | — | systemd timer watchdog that unloads the model under memory pressure |

**Included models:** `gemma-4-26b` (~28 GiB, ~45 t/s, vision) and
`gpt-oss-120b` (~62 GiB, ~47 t/s). An engine-gated appendix covers
*Mistral 5 Nano Preview (NemoChonk 95B)*.

## Requirements

- AMD Ryzen AI Max / Max+ 395 (Strix Halo, iGPU `gfx1151`), **128 GB** RAM
- Ubuntu LTS (24.04+), rootful Docker, ~500 GB free disk for models
- LAN with the ability to set a static IP / DNS name
- ~2–3 h wall time (most of it model downloads)

---

## Phase 1 — Host preparation

### 1.1 BIOS: minimize the fixed iGPU reservation
Enter BIOS setup (F2 at boot) → **iGPU memory / UMA frame buffer = minimum
(512 MB)**. The GPU will borrow RAM dynamically instead; a large fixed
reservation starves it. (If the machine dual-boots Windows, note Windows then
sees little dedicated GPU memory.)

### 1.2 Kernel: cap GPU borrowing at 116 GiB
On 128 GB Strix Halo, Linux owns ~124 GiB. The GPU borrows RAM via GTT; if it
may borrow *everything*, an oversized model evicts the entire desktop and the
box hard-freezes (the kernel does **not** OOM-kill for GPU page allocations —
verified the hard way). Cap it.

`/etc/default/grub`, in `GRUB_CMDLINE_LINUX_DEFAULT`:
```
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash iommu=pt amdgpu.gttsize=118784 ttm.pages_limit=30408704"
```
- `ttm.pages_limit=30408704` — **the real cap**: × 4 KiB = **116 GiB**
- `amdgpu.gttsize=118784` — same number in MiB (deprecated, kept consistent)
- `iommu=pt` — keep IOMMU on (pass-through mode): turning it off disables the
  NPU and DMA protection and breaks device passthrough for VMs

Apply and reboot:
```bash
sudo update-grub && sudo reboot
```

### 1.3 Verify after reboot
```bash
grep -o 'ttm.pages_limit=[0-9]*' /proc/cmdline               # 30408704
cat /sys/class/drm/card*/device/mem_info_vram_total           # ~512 MB (BIOS reserve)
cat /sys/class/drm/card*/device/mem_info_gtt_total            # 124554051584 (=116 GiB)
free -g                                                       # ~124 total
```
**From here on, every model must fit 116 GiB** (weights + KV cache + drafter +
~2 GiB buffers), leaving the OS its share. See “Choosing models” later.

## Phase 2 — Docker + engine image

### 2.1 Docker (rootful, host networking)
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER   # re-login after
```
⚠️ **Do not use rootless Docker**: rootless + host networking masks `/sys`, and
ROCm then cannot see the GPU. The system (rootful) daemon is required.

### 2.2 The engine image
Models run in the Strix Halo toolbox image (llama.cpp *fork* with gfx1151
fixes + validated ROCm runtime). Pick the **newest `strix-llama` tag** on Docker
Hub (`kyuz0/amd-strix-halo-toolboxes`, tags page) and pin it:

```bash
IMG=kyuz0/amd-strix-halo-toolboxes:rocm-10.0-strix-llama_<IMAGE-TAG>
docker pull "$IMG"
```
- Always pin the dated tag; upgrades are a deliberate, validated procedure.
- A known trap: **never** set `GGML_CUDA_ENABLE_UNIFIED_MEMORY` — it corrupts
  output on this stack.
- A model failing with `unknown model architecture` / `unknown pre-tokenizer
  type` means the image predates that model — see “Choosing models”.

## Phase 3 — Config layout + models.ini

Live config lives in `~/llm-router/` (mounted **read-only at the same path**
into containers, so paths inside == paths on the host):

```bash
mkdir -p ~/llm-router
```

### 3.1 Download the models first (Phase 4), then fill `models.ini`
`models.ini` needs **absolute** paths (the INI parser does not expand `~`).
The template ships with `__HOME__` and `<SNAPSHOT>` placeholders:

```bash
sed "s|__HOME__|$HOME|g" templates/models.ini > ~/llm-router/models.ini
# find the real snapshot paths and patch <SNAPSHOT>:
find ~/.cache/llama.cpp/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots -name 'gemma*Q8_K_XL.gguf' -o -name 'mmproj-BF16.gguf'
find ~/.cache/llama.cpp/models--unsloth--gpt-oss-120b-GGUF/snapshots  -name '*00001-of-00002.gguf'
```
Preset conventions (the full list in Appendix A):
- one `[section]` per model; the section name is the model id clients use
- split GGUFs: point at shard `…-00001-of-NNNNN.gguf` — the rest loads automatically
- common: `device = ROCm0`, `n-gpu-layers = all`, `flash-attn = on`, `jinja = true`,
  `load-on-startup = false`, `sleep-idle-seconds = 2700` (idle model frees its memory)

## Phase 4 — Model downloads

Model cache: `~/.cache/llama.cpp` (Hugging Face hub layout).

```bash
# Gemma 4 26B-A4B instruct — vision, ~27 GB, ~45 t/s on this chip
uvx --from 'huggingface_hub[hf_xet]' hf download unsloth/gemma-4-26B-A4B-it-GGUF \
    --cache-dir ~/.cache/llama.cpp \
    --include "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf" --include "mmproj-BF16.gguf"

# gpt-oss-120b — text, ~58 GB, ~47 t/s (5.1B active MoE)
uvx --from 'huggingface_hub[hf_xet]' hf download unsloth/gpt-oss-120b-GGUF \
    --cache-dir ~/.cache/llama.cpp --include "UD-Q8_K_XL/*"
```
- **One `--include` per pattern.** In hf 2.x, extra patterns after a single
  `--include` are treated as exact filenames and the glob is silently dropped.
- Rerunning the same command resumes an interrupted download.
- `uvx` ships with `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

Then finish `~/llm-router/models.ini` (Phase 3.1).

## Phase 5 — The router container

```bash
C=$HOME/.cache/llama.cpp; R=$HOME/llm-router
IMG=kyuz0/amd-strix-halo-toolboxes:rocm-10.0-strix-llama_<IMAGE-TAG>

docker run -d --name llm-router --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  --device /dev/dri --device /dev/kfd \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined --oom-score-adj 1000 \
  -v "$C:$C:ro" -v "$R:$R:ro" \
  "$IMG" llama-server --host 0.0.0.0 --port 8080 \
  --models-preset "$R/models.ini" --models-max 1
```
Non-negotiable flags (every recreate): the two `--device`s, both group-adds,
`seccomp=unconfined`, `--oom-score-adj 1000` (the model worker becomes the
kernel's first OOM victim instead of sshd/dockerd — this is what stopped
daemon-reaping crashes), and **every** read-only mount.

- `-p 127.0.0.1:8080`: the router has **no authentication** — keep it on
  loopback; remote access is Phase 8/Appendix C's job.
- `--models-max 1`: one model resident; a request for another unloads the
  current one (18–40 s). Nothing loads at boot (`load-on-startup = false`);
  an idle model **sleeps** after 45 min and wakes in seconds.

Day-to-day:
```bash
curl -s localhost:8080/v1/models | python3 -m json.tool   # status per model
curl -X POST localhost:8080/models/load   -H 'Content-Type: application/json' -d '{"model":"gemma-4-26b"}'
curl -X POST localhost:8080/models/unload -H 'Content-Type: application/json' -d '{"model":"gemma-4-26b"}'
docker logs -f llm-router          # router + model-worker logs
docker restart llm-router          # after editing models.ini (it is read only at start)
```
API: OpenAI-compatible at `http://127.0.0.1:8080/v1`, `model` = a section name,
any API key accepted. The bundled control page at `http://localhost:8080`
shows load state and load/unload buttons (this machine only; `curl` it with
`--compressed`).

## Phase 6 — Open WebUI

```bash
cp templates/open-webui.env.example ~/llm-router/open-webui.env
# edit: __MACHINE_IP__, and generate a real secret:
sed -i "s|__GENERATE__|$(openssl rand -hex 32)|" ~/llm-router/open-webui.env
chmod 600 ~/llm-router/open-webui.env        # it holds WEBUI_SECRET_KEY — never commit it

docker run -d --name open-webui-lan --network host --restart unless-stopped \
  --env-file ~/llm-router/open-webui.env \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```
Notes:
- `ENABLE_PERSISTENT_CONFIG=false` → connections come **only** from the env
  file; admin-panel edits won't persist. To change anything: edit the env file,
  then `docker rm -f open-webui-lan` + the run command above (the named volume
  — accounts, chats — survives).
- It lists router models automatically; new models appear with no action.
- Binds loopback (`HOST=127.0.0.1` in the env) — LAN access goes through Caddy.

## Phase 7 — LAN HTTPS with Caddy

Browsers only allow mic/secure features on HTTPS or localhost, and LAN clients
need TLS anyway. Caddy's built-in CA issues and auto-renews certs.

```bash
sed -e "s|__MACHINE_IP__|<MACHINE-IP>|g" -e "s|__MACHINE_HOSTNAME__|$(hostname)|g" \
    templates/Caddyfile > ~/llm-router/Caddyfile

docker run -d --name caddy-https --network host --restart unless-stopped \
  -v $HOME/llm-router/Caddyfile:/etc/caddy/Caddyfile:ro \
  -v caddy-data:/data caddy:2
```
- Clients fetch the root CA from `http://<MACHINE-IP>/ca.crt` and install it as
  a trusted root (phones: download → install as certificate profile).
- Firewall (if ufw active):
  `sudo ufw allow from 192.168.0.0/16 to any port 443 proto tcp` (+ same for 80).
- Reload after edits: `docker exec caddy-https caddy reload --config /etc/caddy/Caddyfile`.
- Open WebUI: `https://<MACHINE-IP>` — create the first account (it becomes admin).

## Phase 8 — Safety stack (do not skip on a fresh box)

Already covered: `ttm.pages_limit` (1.2) and `--oom-score-adj 1000` (Phase 5).
Remaining three:

### 8.1 Kernel memory floor
```bash
echo 'vm.min_free_kbytes=2097152' | sudo tee /etc/sysctl.d/99-min-free.conf
sudo sysctl --system
```

### 8.2 Reclaim kdump's reservation (recovers ~2.3 GiB)
```bash
sudo apt purge kdump-tools && sudo update-grub    # takes effect next boot
```

### 8.3 oom-guard watchdog (user systemd timer)
Unloads the model *before* memory pressure becomes a crash:
```bash
install -m 755 templates/oom-guard.sh ~/llm-router/oom-guard.sh
sed "s|__HOME__|$HOME|g" templates/oom-guard.service > ~/.config/systemd/user/oom-guard.service
cp templates/oom-guard.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now oom-guard.timer
sudo loginctl enable-linger $USER    # keeps user services across logout/reboot
```
Threshold: unloads when `MemAvailable < 4 GiB` (override with
`OOM_GUARD_THRESHOLD_MIB`), 10-min cooldown, logs to the journal
(`journalctl --user -t oom-guard`).

## Phase 9 — Dashboard (optional but recommended)

Single-file, stdlib-only page: live CPU/RAM/GPU/disk stats, per-model router
state (loaded / sleeping / unloaded), token throughput and all-time totals
(SQLite; survives router recreation).

```bash
install -m 755 dashboard.py ~/llm-router/dashboard.py
sed "s|__HOME__|$HOME|g" templates/llm-dashboard.service > ~/.config/systemd/user/llm-dashboard.service
systemctl --user daemon-reload
systemctl --user enable --now llm-dashboard
```
It listens on `127.0.0.1:8090`; the Caddyfile (Phase 7) already exposes it at
`https://<MACHINE-IP>/dashboard/`. **The dashboard route has no auth** —
consider Caddy `basicauth` on `/dashboard*` before relying on it beyond a
trusted LAN.

## Phase 10 — Health check

```bash
grep -o 'ttm.pages_limit=[0-9]*' /proc/cmdline                          # 30408704
docker ps --format '{{.Names}}\t{{.Status}}'                            # 3 containers up
systemctl --user is-active llm-dashboard oom-guard.timer                # active
curl -s localhost:8080/v1/models | python3 -c \
  "import json,sys;print({m['id']:m['status']['value'] for m in json.load(sys.stdin)['data']})"
curl -s localhost:3000/health                                           # {"status":true}
echo "GTT used: $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used) / 1073741824 )) GiB"
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-26b","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10}' \
  | python3 -m json.tool                                                 # first load: 10–40 s
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `unknown model architecture` / `unknown pre-tokenizer type` | GGUF newer than the pinned engine image. Don't restart-loop — pick a newer validated tag or drop the model. |
| `no ROCm-capable device` | `/dev/kfd` not passed, missing `video`/`render` group-adds, or rootless Docker (host net masks `/sys`). |
| Model load fails mid-way with allocation errors | Over the 116 GiB budget. Check `free -h` + `mem_info_gtt_used`; smaller quant/ctx; never raise the cap. |
| Desktop sluggish while a model loads | Expected near the cap; oom-guard unloads at <4 GiB. Raise `vm.min_free_kbytes`. |
| First request slow | Model loading (18–40 s) or waking from idle sleep. The router queues it. |
| `415 gzip is not supported` (curl) | Use `curl --compressed`. |
| Open WebUI can't reach models | `OPENAI_API_BASE_URLS` env; container must share the network namespace (host networking). |
| LAN can't reach HTTPS | Firewall: 443/80 from your subnet; cert trust is per client (`/ca.crt`). |

## Choosing models (the chip is the ceiling)

**Ryzen AI Max+ 395:** 40 CU RDNA 3.5 iGPU `gfx1151`, 128 GB unified LPDDR5X
(~256 GB/s theoretical, **~150–200 GB/s effective**). NPU unused by this stack.

| Limit | Value | Consequence |
|---|---|---|
| GPU-addressable memory | 116 GiB (set in Phase 1.2) | weights + KV + drafter + ~2 GiB buffers must fit |
| Practical budget | ≤ ~110 GiB total | over → refuse; don't "test it" on the live router |
| Decode speed | bandwidth-bound | `t/s ≈ effective BW ÷ bytes read per token` |

Check any candidate model on three axes **before downloading**:
1. **Compatibility** — architecture supported by the pinned engine; quant exists;
   vision model ships an `mmproj`.
2. **Size** — `KV ≈ 2 × layers × kv_heads × head_dim × ctx × 1.06 B` (q8_0);
   add weights + drafter + 2 GiB; must be ≤ ~110 GiB. Over budget → pick a
   smaller quant/ctx, an MoE variant, `lazy-mode = on-direct` for huge
   embedding tables, or skip.
3. **Efficiency** — bytes/token ≈ active params × bytes/param + KV traffic.
   Measured anchors: gemma-4-26b (A4B) ~45 t/s; gpt-oss-120b (5.1B active, Q8)
   47 t/s. Sweet spot: **MoE ≤ ~8 B active**, or dense ≤ ~30 B at ≤ Q4.
   Dense 70B-class → single-digit t/s (alert the human first).

## Appendix A — Adding another model

1. Capability + space check (above) and `df -h /`.
2. Download (Phase 4 command; one `--include` per pattern).
3. Preset in `~/llm-router/models.ini`: copy the closest existing `[section]`;
   absolute paths; shard `00001` for splits; big models:
   `cache-type-k/v = q8_0`; large MoE with explicit context: `fit = off` +
   explicit `ctx-size/batch-size/ubatch-size` (batch 2048 is a safe start —
   huge prompt-batches can fail compute-buffer allocation).
   Drafter heads (MTP/DSpark) pair with **any** base quant — drafts are
   verified by the base model — prefer a Q8_0 head; a bigger head is never a
   quality upgrade.
4. `docker restart llm-router`.
5. Verify: `/v1/models`, `POST /models/load`, `docker logs --tail 50`,
   GTT used, one real completion (record `timings`).
   Tip: for new/exotic models, first smoke-test standalone on a scratch port
   (`docker run --rm … <image> llama-server --model … --port 8080 --api-key …`
   mapped to `:8081`) with the router idle — iterate flags risk-free, then
   freeze the working flags into the preset.
6. Commit your `models.ini` somewhere you trust.

## Appendix B — Mistral 5 Nano Preview ("NemoChonk 95B"): engine-gated

> **Status 2026-12-22: NOT yet loadable.** Architecture `nemochonk` was merged
> into upstream llama.cpp on 2026-12-18/19, later than the engine tags above.
> Wait for a `strix-llama` image tag built after the fork synced upstream (watch
> Docker Hub + the engine fork's sync tracking), then validate before presetting.

When a capable tag exists, the validated-by-KLD set and expected budget:

```ini
[nemochonk-95b]
model = __HOME__/.cache/llama.cpp/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/<SNAPSHOT>/UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
mmproj = __HOME__/.cache/llama.cpp/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/<SNAPSHOT>/mmproj-BF16.gguf
mmproj-device = ROCm0
device = ROCm0
n-gpu-layers = all
flash-attn = on
fit = off
load-mode = none
cache-type-k = q8_0
cache-type-v = q8_0
ctx-size = 262144
batch-size = 2048
ubatch-size = 2048
parallel = 1
jinja = true
spec-type = draft-mtp
spec-draft-model = __HOME__/.cache/llama.cpp/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/<SNAPSHOT>/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
spec-draft-device = ROCm0
spec-draft-n-max = 3
spec-draft-adaptive = true
load-on-startup = false
sleep-idle-seconds = 2700
```
Budget: weights 54 GiB + MTP head 3.3 + mmproj 3.2 + KV ~1 GiB @262k
(hybrid SSM — only 8 of 40 layers keep KV) ≈ **62 GiB**; expect 40–55 t/s
(6.7B active, experts natively MXFP4). Sampling per the model card:
`temp 1.0 / top-p 1.0 / min-p 0.005`; reasoning effort via
`chat_template_kwargs: {"reasoning_effort": "low|high|max"}` (default high —
the model *thinks* by default).

## Appendix C — Reaching the models from another machine

The router is loopback-only by design. Two sanctioned patterns:

### C.1 Same LAN — HTTPS route through Caddy (preferred)
Add to the server block (and mind streaming):
```
handle /router/* {
    uri strip_prefix /router
    reverse_proxy 127.0.0.1:8080 { flush_interval -1 }
}
```
Give the router a key on recreate: `--api-key <32-byte-random>` (llama.cpp
checks `Authorization: Bearer`). Clients use `https://<MACHINE-IP>/router/v1` +
that bearer key + the CA from `/ca.crt`. Add Caddy `basicauth` for defense in
depth. This is the right choice whenever the box is reachable by IP.

### C.2 Strix box behind NAT/CGNAT — **reverse SSH tunnel** via a relay
When the machine can't accept inbound connections but *can* reach a box both
you and it can see (small VPS, home NAS with SSH):

```
 Strix box ──ssh -R (persistent)──► relay ──► 127.0.0.2:8080 (loopback on relay)
 your laptop ──ssh -L 8080:127.0.0.2:8080 relay──► localhost:8080 → your harness
```

On the Strix box (`~/.config/systemd/user/reverse-tunnel.service`):
```ini
[Unit]
Description=Reverse SSH tunnel to relay
[Service]
ExecStart=/usr/bin/ssh -N -o BatchMode=yes -o ServerAliveInterval=30 \
    -o ExitOnForwardFailure=yes -R 127.0.0.2:8080:127.0.0.1:8080 relay-user@relay-host
Restart=always
RestartSec=10
[Install]
WantedBy=default.target
```
`systemctl --user enable --now reverse-tunnel` (linger must be on, Phase 8.3).

On the client: `ssh -N -L 8080:127.0.0.2:8080 relay-user@relay-host`, then
point the harness at `http://localhost:8080/v1`.

**Rules that make this safe:**
- Keep the relay-side bind on **loopback** (`127.0.0.2:` or `localhost:`).
  Never `-R 0.0.0.0:8080` — that publishes an unauthenticated inference
  endpoint to the relay's public interface.
- Treat "reachable beyond loopback" as the trigger for `--api-key` on the
  router (C.1). Loopback-only hops don't need one.
- SSH keys only (`BatchMode=yes` proves the session never needs a password).
- `autossh` is an alternative to systemd restart if you lack a systemd user
  session on the Strix box.

## Appendix D — Teardown

```bash
docker rm -f llm-router open-webui-lan caddy-https
docker volume rm open-webui caddy-data            # ⚠ deletes accounts/certs
systemctl --user disable --now llm-dashboard oom-guard.timer
rm -rf ~/llm-router ~/.config/systemd/user/{oom-guard.*,llm-dashboard.*}
sudo rm /etc/sysctl.d/99-min-free.conf
# revert GRUB params + BIOS UMA reservation at the next reboot cycle
# models: rm -rf ~/.cache/llama.cpp  (reclaims hundreds of GB)
```

---

*Numbers in this document (GiB footprints, t/s) were measured on a Framework
Desktop, Ryzen AI Max+ 395, 128 GB, Ubuntu LTS, engine tag
`rocm-10.0-strix-llama_20261216T211841` (December 2026).*
