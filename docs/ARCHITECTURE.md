# PixLingo AI (Darkroom) — Architecture

This document describes what the codebase currently implements.

## Caption Engines

The backend exposes two selectable engines behind `POST /captions`:

- **Version 1** (`engine="ours"`): My trained **ResNet-50** encoder (frozen, `7×7` spatial grid flattened to `49` tokens of `2048` dims, projected to `256` dims with learnable positional embeddings) + 3-layer **Transformer decoder** (`model/model.py`, `model/best_model.pt`, `model/vocab.json`, `3,639` words, trained on Flickr8k). Loaded once at startup on CPU with `pretrained=False` and `weights_only=True`.
- **Version 2** (`engine="blip"`): Pretrained **BLIP** (`Salesforce/blip-image-captioning-base`) loaded lazily on CPU on first use via Hugging Face `transformers`.

> In the frontend UI, these engines are displayed as **Version 1** and **Version 2**.

---

## 1. System Architecture

```mermaid
flowchart LR
    Browser["Browser (React + Vite + Tailwind)\nServed from frontend/dist"]
    API["FastAPI Server (backend/main.py)\nPort 8000 | _caption_lock (1 job at a time)"]
    V1["Version 1 (engine='ours')\nTrained ResNet-50 + Transformer\n(model/model.py, best_model.pt, vocab.json)"]
    V2["Version 2 (engine='blip')\nPretrained BLIP (lazy CPU load)\nSalesforce/blip-image-captioning-base"]
    Feedback["Local Feedback Folder\ndata/feedback/images/\ndata/feedback/captions.csv\n(localhost-only, gitignored)"]

    Browser -- "GET / and /assets/*" --> API
    Browser -- "GET /health" --> API
    Browser -- "POST /caption, POST /captions" --> API
    Browser -- "GET / POST / PATCH / DELETE /feedback\n(blocked through tunnels or proxies)" --> API

    API -- "In-memory RGB tensor" --> V1
    API -- "In-memory RGB PIL image" --> V2
    API -- "Save / update / delete on click\n(require_localhost guard)" --> Feedback
```

---

## 2. Upload a Photo to Caption

`POST /captions` runs one job at a time via `_caption_lock` (inference runs in a worker thread with `asyncio.to_thread` so `GET /health` remains responsive). In Compare mode, the frontend calls **Version 1** first and then **Version 2** sequentially so it does not hit the `429` lock.

```mermaid
flowchart TD
    Start["User uploads, drops, or pastes photo"] --> ClientCheck{"Frontend check:\nJPG, PNG, or WEBP\nand <= 5 MB?"}
    ClientCheck -- "No" --> ClientErr["Show validation error\n(no upload sent)"]
    ClientCheck -- "Yes" --> Post["POST /captions\n(file, engine, start_with, avoid, exclude)"]
    Post --> Busy{"_caption_lock\nalready locked?"}
    Busy -- "Yes" --> Err429["HTTP 429\nAnother job is running"]
    Busy -- "No" --> Prep["Read bytes in memory (max 5 MB)\nVerify real format via Pillow\nApply EXIF rotation & convert to RGB\n(never saved to disk)"]
    Prep --> ValidImg{"Valid image &\nno start/avoid conflict?"}
    ValidImg -- "No" --> Err400["HTTP 400 / 413\nClear error detail"]
    ValidImg -- "Yes" --> Branch{"Selected engine?"}

    Branch -- "Version 1 ('ours')" --> OursRun["Encode once with ResNet-50\nBest guess: beam_size=3\nAlternatives: wider beam search\nno_repeat_ngram_size=3\n(OOV warnings returned)"]
    Branch -- "Version 2 ('blip')" --> BlipLoad["Load BLIP on CPU\n(first call only)"] --> BlipRun["Best guess: num_beams=3\nAlternatives: wider beam search\nno_repeat_ngram_size=3\n(bad_words_ids for avoid)"]

    OursRun --> Resp["Return JSON:\ncaptions, time_seconds, warnings"]
    BlipRun --> Resp
    Resp --> UI["Render reply card:\n4 selectable captions\n(Best guess first, typing reveal,\ncopy, edit, favorite, PNG export)"]
```

---

## 3. Training in Colab (`model/train_colab.ipynb`)

The training notebook is self-contained (it embeds the exact code from `model/model.py`) and targets a Google Colab T4 GPU. It writes checkpoints and metadata to `MyDrive/captioner_v2/`.

```mermaid
flowchart TD
    A["Verify Colab T4 GPU\n& set seed (42)"] --> B["Mount Google Drive\nCreate MyDrive/captioner_v2/"]
    B --> C["Download Flickr8k via\nkagglehub.dataset_download('adityajn105/flickr8k')\nLocate Images/ and captions.txt"]
    C --> D["Create or reuse 80/10/10 split\nby unique image filename (splits.json)\nBuild or reuse vocab.json (train only, min_freq=3)"]
    D --> E["Cache frozen ResNet-50 FP16 features\non /content/feature_cache/\n(3 augmented train views + 1 val view;\ntest set NOT cached)"]
    E --> F["Stage 1: Frozen ResNet-50\nTrain proj, LayerNorm, pos_embed, decoder\nUp to 30 epochs | Patience 7 | AMP\nSave last_checkpoint.pt every epoch\nSave stage1_best_model.pt on best val loss"]
    F --> G["Full validation eval (Stage 1)\nVal loss + beam search BLEU-1..4\nSave stage1_val_metrics.json"]
    G --> H{"RUN_STAGE2_FINETUNE\nset to True?\n(default: False)"}
    H -- "No" --> K
    H -- "Yes" --> I["Stage 2: Unfreeze layer4 conv weights\n(BatchNorm2d frozen in eval mode)\nRaw augmented images | diff LRs (1e-5 / 5e-5)\nSave stage2_last_checkpoint.pt every epoch\nSave stage2_best_model.pt on best val loss"]
    I --> J{"Full val BLEU-4:\nStage 2 > Stage 1?"}
    J -- "Yes" --> J1["Update best_model.pt & winner.json\nto stage2_finetune"]
    J -- "No" --> J2["Keep Stage 1 best_model.pt"]
    J1 --> K{"RUN_FINAL_TEST_EVAL\nset to True?\n(default: False)"}
    J2 --> K
    K -- "Yes (run once)" --> L["Run end-to-end raw RGB beam search\non ALL held-out test images\nSave final_test_metrics.json"]
    K -- "No" --> Done["Download best_model.pt & vocab.json\nto local model/ folder"]
    L --> Done
```

---

## 4. "Save for training" Flow

The **Save for training** button appears only on **Version 2** reply cards and only when the backend permits localhost access. Normal caption uploads are never saved to disk.

```mermaid
flowchart TD
    Click["User clicks 'Save for training'\non a Version 2 reply card\n(uses selected or edited caption)"] --> Send["POST /feedback\n(file + caption)"]
    Send --> Guard{"require_localhost(request):\nclient in 127.0.0.1 / ::1,\nno proxy/tunnel headers,\nlocalhost Host header?"}
    Guard -- "No" --> Deny["HTTP 403\nRejected (button & panel hidden\nwhen GET /feedback returns 403)"]
    Guard -- "Yes" --> Val["Validate JPG/PNG/WEBP (<= 5 MB)\nand non-empty caption\nCompute SHA-256[:16] filename"]
    Val --> Exists{"Image hash already\nin captions.csv?"}
    Exists -- "No" --> WriteNew["Save image to data/feedback/images/\nAppend (image, caption) row\nto data/feedback/captions.csv"]
    Exists -- "Yes" --> Update["Update existing caption row\nin data/feedback/captions.csv\n(no duplicate image)"]
    WriteNew --> Panel["Sidebar 'Training examples' panel\n(GET /feedback, /feedback/images/{file})\nCount, thumbnails, Edit (PATCH), Delete (DELETE)"]
    Update --> Panel
    Panel -. "planned, not built yet" .-> Retrain["Retrain / fine-tune Version 1\nusing saved feedback examples\n(planned, not built yet)"]

    style Retrain stroke-dasharray: 5 5
```

---

## Repository Directory Tree

Excludes `.venv/`, `node_modules/`, `dist/`, `data/`, model weights (`*.pt`), local backups, `.env*`, and logs.

```text
PixLingo-AI/
├── .gitignore
├── README.md
├── requirements.txt
├── start.ps1
├── backend/
│   └── main.py
├── docs/
│   └── ARCHITECTURE.md
├── frontend/
│   ├── .gitignore
│   ├── .oxlintrc.json
│   ├── README.md
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   ├── public/
│   │   ├── favicon.svg
│   │   └── icons.svg
│   └── src/
│       ├── App.css
│       ├── App.jsx
│       ├── index.css
│       ├── main.jsx
│       ├── assets/
│       │   ├── hero.png
│       │   ├── react.svg
│       │   └── vite.svg
│       ├── components/
│       │   └── Icons.jsx
│       └── utils/
│           └── exportPrint.js
└── model/
    ├── model.py
    ├── train_colab.ipynb
    └── vocab.json
```

---

## Security & Operational Notes

- **Upload safety:** `/caption` and `/captions` process uploaded bytes strictly in memory (`io.BytesIO`), enforce a `5 MB` cap, verify real image format via Pillow (`JPEG`, `PNG`, `WEBP`), and run at most one caption job at a time (`_caption_lock`).
- **Localhost-only feedback:** `/feedback` endpoints reject non-loopback clients, proxy/tunnel headers (`cf-connecting-ip`, `cf-ray`, `cf-visitor`, `x-forwarded-for`, `x-real-ip`, `x-forwarded-host`, `forwarded`, `true-client-ip`), and non-localhost `Host` headers.
- **No path traversal:** Both static file serving (`frontend/dist`) and feedback thumbnail serving (`data/feedback/images/`) resolve paths and verify `is_relative_to(...)`.
- **No retraining pipeline yet:** `data/feedback/` only collects and manages curated `(image, caption)` pairs on disk; automated retraining using those examples is **planned, not built yet**.
