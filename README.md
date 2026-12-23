# Darkroom — AI Image Captioner

A darkroom-inspired web app that generates captions for uploaded photos using **two selectable engines**:

- **My model:** Pretrained **ResNet-50** (spatial `7×7` features) + 3-layer **Transformer decoder**, trained on **Flickr8k** (`model/best_model.pt`, CPU inference).
- **BLIP (optional comparison):** `Salesforce/blip-image-captioning-base`, loaded lazily on CPU on first use via Hugging Face `transformers`.

Built with **PyTorch**, **FastAPI**, and **React + Vite + Tailwind CSS**.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for architecture and workflow diagrams.

---

## Features

- **Darkroom UI:** Full-screen landing view, 2.5s print developing animation with safelight glow, and two-column workspace (print + Caption Studio).
- **Safe beam search (no random sampling):** Always shows the `beam_size=3` result first as **Best guess** (selected by default), plus distinct top beam alternatives with trigram (`no_repeat_ngram_size=3`) repetition blocking.
- **Model toggle:** Switch live between **My model** and **BLIP** on the same photo.
- **Interactive controls:** *Start with* prefix forcing, *Avoid words* masking (with vocabulary warnings for our model), *More captions*, manual caption editing, favorites filter, copy caption, PNG print export, and a 35mm film-strip session history.
- **Input methods:** Drag & drop, file picker, or clipboard paste (`Ctrl+V` / `Cmd+V`).
- **Safety defaults:** One caption job at a time (`429` if busy), 5 MB upload limit, strict JPG/PNG/WEBP format verification, EXIF auto-rotation, and **zero uploaded images saved to disk**.
- **Single-server deployment:** FastAPI serves the built `frontend/dist` app on port `8000` alongside `/health`, `/caption`, and `/captions`.

---

## Project Structure

```text
image-captioner/
├── model/
│   ├── model.py              # ResNet-50 encoder + Transformer decoder + beam search
│   ├── train_colab.ipynb     # Self-contained Colab T4 training notebook (v2)
│   ├── best_model.pt         # Trained checkpoint (gitignored — place here locally)
│   └── vocab.json            # Vocabulary built from Flickr8k training captions
├── backend/
│   └── main.py               # FastAPI server + static frontend hosting + lazy BLIP
├── frontend/
│   ├── src/App.jsx           # Darkroom React UI
│   ├── src/App.backup.jsx    # Previous simple UI backup
│   └── src/utils/exportPrint.js  # Canvas PNG print exporter
├── start.ps1                 # Starts backend + Cloudflare quick tunnel
├── requirements.txt          # CPU-only PyTorch + FastAPI + transformers
├── .gitignore
└── README.md
```

---

## How It Works

1. **Image upload:** The frontend validates file type (`JPG`/`PNG`/`WEBP`) and size (`≤ 5 MB`) and sends the image to `POST /captions` using relative URLs in production (or `VITE_API_URL` in dev).
2. **Preprocessing:** FastAPI reads the bytes in memory (never writes uploads to disk), checks the real image format via Pillow, applies EXIF orientation, and converts to RGB.
3. **Inference (one job at a time on CPU):**
   - **My model:** Extracts `49` spatial `2048`-dim tokens from frozen ResNet-50, projects them to `256` dims, and decodes captions with our Transformer decoder using beam search (`beam_size=3` for *Best guess*, wider beam search for alternatives) and trigram repetition blocking.
   - **BLIP:** Lazily loads `Salesforce/blip-image-captioning-base` on first click and decodes with `num_beams=3` + `no_repeat_ngram_size=3`.
4. **Print developing:** The frontend displays the uploaded image developing into color with the chosen handwritten caption underneath, ready to edit, star, copy, or export as PNG.

---

## Setup

### 1. Python Environment (CPU-only)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Make sure `model/best_model.pt` and `model/vocab.json` are placed in `model/`. (Both are trained using `model/train_colab.ipynb` on a Google Colab T4 GPU; `*.pt` files are ignored by Git.)

### 2. Frontend Build

> **Windows PowerShell note:** If plain `npm` is blocked by script execution policy, use `npm.cmd`.

```powershell
cd frontend
npm.cmd install
npm.cmd run build
```

Production builds call relative API URLs (`/health`, `/caption`, `/captions`). Dev mode (`npm.cmd run dev`) reads `frontend/.env.development` (`VITE_API_URL=http://127.0.0.1:8000`).

### 3. Run Locally (Single Website on Port 8000)

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser. Interactive API docs are at `http://127.0.0.1:8000/docs`.

### 4. Share a Temporary Public Link (Cloudflare Quick Tunnel)

Install `cloudflared` once:

```powershell
winget install --id Cloudflare.cloudflared --exact
```

Then run:

```powershell
.\start.ps1
```

This starts the backend on port `8000`, opens a Cloudflare quick tunnel, and prints the live `https://*.trycloudflare.com` URL. **To stop everything, press `Ctrl+C` in that PowerShell window.**

---

## API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | `GET` | Model readiness, `blip_loaded`, `busy` lock status, and frontend build status |
| `/caption` | `POST` | Single `beam_size=3` caption from **My model** (`file` form field) |
| `/captions` | `POST` | 4 beam-search captions (`Best guess` + 3 alternatives) with `engine` (`ours`/`blip`), `start_with`, `avoid`, and `exclude` |

---

## Limitations

- **My model** was trained on **Flickr8k** (~6,500 training images, `3,639`-word vocabulary), so it knows common outdoor/dog/sports scenes well but can misread close-up faces, emotions, indoor objects, or rare scenes.
- **BLIP** is significantly larger (~990 MB download on first use) and slower on CPU (~2–6s per image), but generalizes much better to everyday photos.
- Both models can still make mistakes or hallucinate details — always review generated captions before relying on them.
- The backend intentionally allows **one caption job at a time** on CPU to avoid memory/CPU spikes under public links.
- Cloudflare quick tunnels (`trycloudflare.com`) generate a temporary URL that changes every time you restart `start.ps1` and goes offline as soon as you stop it.
