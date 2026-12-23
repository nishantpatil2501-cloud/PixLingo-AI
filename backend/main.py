import asyncio
import csv
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

# Resolve project root so imports and model paths work from any working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.model import ImageCaptioner, get_image_transform

MODEL_PATH = ROOT_DIR / "model" / "best_model.pt"
VOCAB_PATH = ROOT_DIR / "model" / "vocab.json"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
FEEDBACK_DIR = ROOT_DIR / "data" / "feedback"
FEEDBACK_IMAGES_DIR = FEEDBACK_DIR / "images"
FEEDBACK_CSV_PATH = FEEDBACK_DIR / "captions.csv"
BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"

PROXY_HEADERS = (
    "cf-connecting-ip",
    "cf-ray",
    "cf-visitor",
    "x-forwarded-for",
    "x-real-ip",
    "x-forwarded-host",
    "forwarded",
    "true-client-ip",
)
FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
_feedback_lock = threading.Lock()

ALLOWED_ORIGINS = ["http://localhost:5173"]
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
BEAM_SIZE = 3
MAX_GEN_LEN = 25
NO_REPEAT_NGRAM_SIZE = 3

# Guards: allow strictly one caption job at a time (without blocking GET /health)
_caption_lock = asyncio.Lock()
_blip_lock = threading.Lock()


def tokenize_words(text: str) -> list[str]:
    """Extract lowercase alphabetic words matching training tokenization."""
    if not text:
        return []
    return re.findall(r"[a-z]+", text.lower())


def decode_token_ids(
    token_ids: list[int],
    idx2word: list[str],
    pad_idx: int,
    sos_idx: int,
    eos_idx: int,
    start_words_override: list[str] | None = None,
) -> str:
    """Convert predicted token IDs back into a plain English caption string."""
    words = []
    for pos, idx in enumerate(token_ids):
        if idx == eos_idx:
            break
        if idx in (pad_idx, sos_idx):
            continue
        if start_words_override and pos < len(start_words_override):
            words.append(start_words_override[pos])
        elif 0 <= idx < len(idx2word):
            words.append(idx2word[idx])
    return " ".join(words)


def get_blip(app: FastAPI):
    """Lazily load Salesforce/blip-image-captioning-base on CPU on first use."""
    if getattr(app.state, "blip_model", None) is not None:
        return app.state.blip_processor, app.state.blip_model

    with _blip_lock:
        if getattr(app.state, "blip_model", None) is not None:
            return app.state.blip_processor, app.state.blip_model

        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="BLIP requires the 'transformers' package. Install it in .venv and restart the backend.",
            ) from exc

        processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID).to("cpu")
        model.eval()

        app.state.blip_processor = processor
        app.state.blip_model = model
        return processor, model


def build_blip_bad_words_ids(tokenizer, avoid_words: list[str]) -> list[list[int]]:
    """Convert avoided words into token-ID lists understood by BLIP generate()."""
    bad_ids: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for word in avoid_words:
        for variant in (word, f" {word}"):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            key = tuple(ids)
            if ids and key not in seen:
                seen.add(key)
                bad_ids.append(ids)
    return bad_ids


async def read_and_prepare_image(file: UploadFile) -> Image.Image:
    """Validate an uploaded JPG, PNG, or WEBP file (<= 5 MB) in memory (never saved to disk)."""
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPG, PNG, or WEBP image.",
        )
    if content_type and content_type not in ALLOWED_CONTENT_TYPES and content_type != "application/octet-stream":
        raise HTTPException(
            status_code=400,
            detail="Unsupported content type. Please upload a JPG, PNG, or WEBP image.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum allowed size is 5 MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid image format. Only JPG, PNG, and WEBP images are supported.",
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file as a valid JPG, PNG, or WEBP image.",
        )


def run_ours_beam_single(model: ImageCaptioner, vocab: dict, transform, rgb_image: Image.Image):
    """Run single beam-search caption on CPU for POST /caption."""
    image_tensor = transform(rgb_image)
    start_time = time.perf_counter()
    token_ids = model.generate_beam(
        image_tensor,
        sos_idx=vocab["sos_idx"],
        eos_idx=vocab["eos_idx"],
        max_len=MAX_GEN_LEN,
        beam_size=BEAM_SIZE,
        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
    )
    elapsed_seconds = round(time.perf_counter() - start_time, 3)
    caption = decode_token_ids(
        token_ids,
        idx2word=vocab["idx2word"],
        pad_idx=vocab["pad_idx"],
        sos_idx=vocab["sos_idx"],
        eos_idx=vocab["eos_idx"],
    )
    return {"caption": caption, "time_seconds": elapsed_seconds}


def run_ours_candidates(
    model: ImageCaptioner,
    vocab: dict,
    transform,
    rgb_image: Image.Image,
    start_words: list[str],
    avoid_words: list[str],
    exclude_texts: set[str],
):
    """Run 'Best guess' (beam_size=3) + safe distinct beam alternatives on CPU."""
    word2idx: dict[str, int] = vocab["word2idx"]
    idx2word: list[str] = vocab["idx2word"]
    pad_idx: int = vocab["pad_idx"]
    sos_idx: int = vocab["sos_idx"]
    eos_idx: int = vocab["eos_idx"]
    unk_idx: int = vocab["unk_idx"]

    unknown_start_words = list(dict.fromkeys(w for w in start_words if w not in word2idx))
    unknown_avoid_words = list(dict.fromkeys(w for w in avoid_words if w not in word2idx))

    warnings: list[str] = []
    if unknown_start_words:
        warnings.append(
            f"Not in vocabulary (kept as typed): {', '.join(unknown_start_words)}"
        )
    if unknown_avoid_words:
        warnings.append(
            f"Not in vocabulary (already cannot appear): {', '.join(unknown_avoid_words)}"
        )

    prefix_ids = [word2idx.get(w, unk_idx) for w in start_words]
    banned_ids: set[int] = {unk_idx}
    for w in avoid_words:
        if w in word2idx:
            banned_ids.add(word2idx[w])

    image_tensor = transform(rgb_image)
    start_time = time.perf_counter()

    alt_beam_size = min(24, max(12, len(exclude_texts) + 8))
    raw_candidates = model.generate_candidates(
        image_tensor,
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        num_captions=4 + len(exclude_texts),
        beam_size=BEAM_SIZE,
        alt_beam_size=alt_beam_size,
        max_len=MAX_GEN_LEN,
        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
        prefix_ids=prefix_ids,
        banned_ids=banned_ids,
    )

    captions_out: list[dict] = []
    seen_texts: set[str] = set()
    for cand in raw_candidates:
        text = decode_token_ids(
            cand["tokens"],
            idx2word=idx2word,
            pad_idx=pad_idx,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            start_words_override=start_words,
        ).strip()
        norm = text.lower()
        if not text or norm in seen_texts:
            continue
        if cand["method"] != "best_guess" and norm in exclude_texts:
            continue
        seen_texts.add(norm)
        captions_out.append({"text": text, "method": cand["method"]})
        if len(captions_out) >= 4:
            break

    elapsed_seconds = round(time.perf_counter() - start_time, 3)
    return {
        "captions": captions_out,
        "time_seconds": elapsed_seconds,
        "unknown_start_words": unknown_start_words,
        "unknown_avoid_words": unknown_avoid_words,
        "warnings": warnings,
    }


def run_blip_captions(
    processor,
    blip_model,
    rgb_image: Image.Image,
    start_with_text: str,
    avoid_words: list[str],
    exclude_texts: set[str],
    target_count: int = 4,
) -> list[dict]:
    """Generate 'Best guess' (num_beams=3) + safe top beam alternatives with BLIP on CPU."""
    prompt = start_with_text.strip()
    if prompt:
        inputs = processor(images=rgb_image, text=prompt, return_tensors="pt")
    else:
        inputs = processor(images=rgb_image, return_tensors="pt")

    bad_words_ids = build_blip_bad_words_ids(processor.tokenizer, avoid_words)
    common_kwargs = {
        "max_new_tokens": 30,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE,
        "early_stopping": True,
    }
    if bad_words_ids:
        common_kwargs["bad_words_ids"] = bad_words_ids

    results: list[dict] = []
    seen_all: set[str] = set()

    with torch.no_grad():
        best_out = blip_model.generate(
            **inputs,
            num_beams=BEAM_SIZE,
            num_return_sequences=1,
            **common_kwargs,
        )
        best_text = processor.decode(best_out[0], skip_special_tokens=True).strip()
        if best_text:
            seen_all.add(best_text.lower())
            results.append({"text": best_text, "method": "best_guess"})

        alt_beams = min(12, max(6, len(exclude_texts) + target_count + 2))
        alt_out = blip_model.generate(
            **inputs,
            num_beams=alt_beams,
            num_return_sequences=alt_beams,
            **common_kwargs,
        )
        for seq in alt_out:
            text = processor.decode(seq, skip_special_tokens=True).strip()
            norm = text.lower()
            if not text or norm in seen_all or norm in exclude_texts:
                continue
            seen_all.add(norm)
            results.append({"text": text, "method": "beam_alt"})
            if len(results) >= target_count:
                break

    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load our trained checkpoint and vocab once on CPU; BLIP loads lazily on first use."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model checkpoint not found at {MODEL_PATH}")
    if not VOCAB_PATH.is_file():
        raise RuntimeError(f"Vocabulary file not found at {VOCAB_PATH}")

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    device = torch.device("cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)

    model = ImageCaptioner(**checkpoint["config"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    app.state.model = model
    app.state.vocab = vocab
    app.state.transform = get_image_transform()
    app.state.device = str(device)
    app.state.blip_processor = None
    app.state.blip_model = None
    app.state.model_meta = {
        "stage": checkpoint.get("stage", "unknown"),
        "epoch": checkpoint.get("epoch"),
        "vocab_size": len(vocab["idx2word"]),
    }

    yield


app = FastAPI(title="AI Image Captioning API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Report readiness for our model, BLIP status, and whether a caption job is busy."""
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    return {
        "status": "ok" if model_loaded else "loading",
        "model_loaded": model_loaded,
        "blip_loaded": getattr(app.state, "blip_model", None) is not None,
        "busy": _caption_lock.locked(),
        "frontend_built": (FRONTEND_DIST_DIR / "index.html").is_file(),
        "device": getattr(app.state, "device", "cpu"),
        **getattr(app.state, "model_meta", {}),
    }


@app.post("/caption")
async def generate_caption(file: UploadFile = File(...)):
    """Generate a single beam-search caption (beam_size=3, trigram block). One job at a time."""
    if _caption_lock.locked():
        raise HTTPException(
            status_code=429,
            detail="Another caption job is currently running. Please wait a moment and try again.",
        )

    async with _caption_lock:
        rgb_image = await read_and_prepare_image(file)
        return await asyncio.to_thread(
            run_ours_beam_single,
            app.state.model,
            app.state.vocab,
            app.state.transform,
            rgb_image,
        )


@app.post("/captions")
async def generate_captions(
    file: UploadFile = File(...),
    engine: str = Form("ours"),
    start_with: str = Form(""),
    avoid: str = Form(""),
    exclude: str = Form("[]"),
):
    """Return 4 beam search captions with trigram repetition blocking. One job at a time."""
    selected_engine = (engine or "ours").strip().lower()
    if selected_engine not in {"ours", "blip"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported engine. Choose 'ours' or 'blip'.",
        )

    if _caption_lock.locked():
        raise HTTPException(
            status_code=429,
            detail="Another caption job is currently running. Please wait a moment and try again.",
        )

    async with _caption_lock:
        rgb_image = await read_and_prepare_image(file)

        start_words = tokenize_words(start_with)
        avoid_words = tokenize_words(avoid)

        overlap = [w for w in dict.fromkeys(start_words) if w in set(avoid_words)]
        if overlap:
            raise HTTPException(
                status_code=400,
                detail=f"You can't both start with and avoid: {', '.join(overlap)}.",
            )

        exclude_texts: set[str] = set()
        try:
            parsed_exclude = json.loads(exclude) if exclude else []
            if isinstance(parsed_exclude, list):
                exclude_texts = {
                    str(item).strip().lower()
                    for item in parsed_exclude
                    if str(item).strip()
                }
        except json.JSONDecodeError:
            exclude_texts = set()

        if selected_engine == "blip":
            processor, blip_model = await asyncio.to_thread(get_blip, app)
            start_time = time.perf_counter()
            captions_out = await asyncio.to_thread(
                run_blip_captions,
                processor,
                blip_model,
                rgb_image,
                " ".join(start_words),
                list(dict.fromkeys(avoid_words)),
                exclude_texts,
                4,
            )
            elapsed_seconds = round(time.perf_counter() - start_time, 3)
            return {
                "engine": "blip",
                "blip_loaded": True,
                "captions": captions_out,
                "time_seconds": elapsed_seconds,
                "start_with": " ".join(start_words),
                "avoid": list(dict.fromkeys(avoid_words)),
                "unknown_start_words": [],
                "unknown_avoid_words": [],
                "warnings": [],
            }

        result = await asyncio.to_thread(
            run_ours_candidates,
            app.state.model,
            app.state.vocab,
            app.state.transform,
            rgb_image,
            start_words,
            avoid_words,
            exclude_texts,
        )
        return {
            "engine": "ours",
            "blip_loaded": getattr(app.state, "blip_model", None) is not None,
            "start_with": " ".join(start_words),
            "avoid": list(dict.fromkeys(avoid_words)),
            **result,
        }


# --- Localhost-only training feedback storage ---
def require_localhost(request: Request) -> None:
    """Allow training feedback endpoints ONLY from this laptop (reject tunnels/LAN)."""
    client_host = request.client.host if request.client else ""
    if client_host not in {"127.0.0.1", "::1"}:
        raise HTTPException(status_code=403, detail="Only allowed from localhost.")

    for header in PROXY_HEADERS:
        if request.headers.get(header):
            raise HTTPException(
                status_code=403,
                detail="Not allowed through a tunnel or proxy.",
            )

    host_header = (request.headers.get("host") or "").strip().lower()
    if host_header.startswith("["):
        hostname = host_header.split("]", 1)[0] + "]"
    else:
        hostname = host_header.split(":", 1)[0]
    if hostname not in {"127.0.0.1", "localhost", "[::1]"}:
        raise HTTPException(status_code=403, detail="Only allowed from localhost.")


def _read_feedback_rows() -> list[dict[str, str]]:
    if not FEEDBACK_CSV_PATH.is_file():
        return []
    with open(FEEDBACK_CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [
            {"image": row["image"], "caption": row["caption"]}
            for row in reader
            if row.get("image") and row.get("caption") is not None
        ]


def _write_feedback_rows(rows: list[dict[str, str]]) -> None:
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = FEEDBACK_CSV_PATH.with_suffix(".csv.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, FEEDBACK_CSV_PATH)


def _clean_feedback_caption(text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        raise HTTPException(status_code=400, detail="Caption cannot be empty.")
    return cleaned


def _safe_feedback_image_path(filename: str) -> Path:
    if not filename or Path(filename).name != filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid feedback image filename.")
    root = FEEDBACK_IMAGES_DIR.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid feedback image filename.")
    return target


@app.get("/feedback")
def list_feedback(request: Request):
    require_localhost(request)
    with _feedback_lock:
        rows = _read_feedback_rows()
    items = list(reversed(rows))
    return {"count": len(items), "items": items}


@app.get("/feedback/images/{filename}")
def get_feedback_image(filename: str, request: Request):
    require_localhost(request)
    target = _safe_feedback_image_path(filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Training example image not found.")
    return FileResponse(target)


@app.post("/feedback")
async def save_feedback(
    request: Request,
    file: UploadFile = File(...),
    caption: str = Form(...),
):
    require_localhost(request)
    cleaned_caption = _clean_feedback_caption(caption)

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum allowed size is 5 MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = img.format
            if fmt not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid image format. Only JPG, PNG, and WEBP images are supported.",
                )
            img.load()
            ext = FORMAT_TO_EXT[fmt]
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file as a valid JPG, PNG, or WEBP image.",
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    image_name = f"{digest}{ext}"

    with _feedback_lock:
        FEEDBACK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        image_path = _safe_feedback_image_path(image_name)
        if not image_path.is_file():
            tmp_img = image_path.with_suffix(image_path.suffix + ".tmp")
            tmp_img.write_bytes(raw_bytes)
            os.replace(tmp_img, image_path)

        rows = _read_feedback_rows()
        updated = False
        for row in rows:
            if row["image"] == image_name:
                row["caption"] = cleaned_caption
                updated = True
                break
        if not updated:
            rows.append({"image": image_name, "caption": cleaned_caption})
        _write_feedback_rows(rows)

    return {
        "image": image_name,
        "caption": cleaned_caption,
        "updated": updated,
        "count": len(rows),
    }


@app.patch("/feedback/{filename}")
async def update_feedback(
    filename: str,
    request: Request,
    caption: str = Form(...),
):
    require_localhost(request)
    _safe_feedback_image_path(filename)
    cleaned_caption = _clean_feedback_caption(caption)

    with _feedback_lock:
        rows = _read_feedback_rows()
        found = False
        for row in rows:
            if row["image"] == filename:
                row["caption"] = cleaned_caption
                found = True
                break
        if not found:
            raise HTTPException(status_code=404, detail="Training example not found.")
        _write_feedback_rows(rows)

    return {"image": filename, "caption": cleaned_caption, "count": len(rows)}


@app.delete("/feedback/{filename}")
def delete_feedback(filename: str, request: Request):
    require_localhost(request)
    target = _safe_feedback_image_path(filename)

    with _feedback_lock:
        rows = _read_feedback_rows()
        new_rows = [row for row in rows if row["image"] != filename]
        if len(new_rows) == len(rows):
            raise HTTPException(status_code=404, detail="Training example not found.")
        _write_feedback_rows(new_rows)
        if target.is_file():
            target.unlink()

    return {"deleted": filename, "count": len(new_rows)}


# --- Serve built React frontend (single website on port 8000) ---
if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="assets",
    )


@app.get("/{full_path:path}")
def serve_frontend(full_path: str):
    """Serve static files from frontend/dist or fall back to index.html for SPA routes."""
    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=503,
            detail="Frontend build not found. Run 'npm.cmd run build' inside frontend/.",
        )

    if full_path:
        dist_root = FRONTEND_DIST_DIR.resolve()
        candidate = (dist_root / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(candidate)

    return FileResponse(index_file)
