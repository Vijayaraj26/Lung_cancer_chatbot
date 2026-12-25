import base64
import io
import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pymupdf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from safetensors.torch import load_file
from torchvision import transforms as T

from lungnet import LungNet

BASE_DIR = Path(__file__).resolve().parent
SAFETY_NOTICE = "Research demo, not a medical diagnosis"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTS = {".png", ".jpg", ".jpeg"}
ALLOWED_MIMES = {"image/png", "image/jpeg", "image/jpg"}
ALLOWED_STAGES = {"I", "II", "III", "IV", "none", "unknown"}

with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)
with open(BASE_DIR / "knowledge_base.json", "r", encoding="utf-8") as f:
    KB = json.load(f)
with open(BASE_DIR / "metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

DEVICE = torch.device("cpu")
MODEL = LungNet(CFG["n_types"], CFG["n_stages"], pretrained=False)
MODEL.load_state_dict(load_file(str(BASE_DIR / "model.safetensors"), device="cpu"))
MODEL.to(DEVICE)
MODEL.eval()
MODEL_LOCK = threading.Lock()

TRANSFORM = T.Compose(
    [
        T.Resize((CFG["img_size"], CFG["img_size"])),
        T.ToTensor(),
        T.Normalize(CFG["mean"], CFG["std"]),
    ]
)

TYPE_LABELS = {
    "adenocarcinoma": "Adenocarcinoma",
    "benign": "Benign Nodule",
    "large.cell.carcinoma": "Large Cell Carcinoma",
    "normal": "Normal",
    "squamous.cell.carcinoma": "Squamous Cell Carcinoma",
}

app = FastAPI(title="LungNet CT Research Console", version="1.0.0")


def _encode_png_b64(rgb_arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_png(data_url: Optional[str]) -> Optional[bytes]:
    if not data_url or not isinstance(data_url, str):
        return None
    if not data_url.startswith("data:image/png;base64,"):
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        return raw
    except Exception:
        return None


def _validate_image_upload(file: UploadFile, raw: bytes) -> Image.Image:
    filename = (file.filename or "").strip()
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Invalid file extension. Upload a PNG or JPG/JPEG CT slice.")

    ctype = (file.content_type or "").lower().split(";")[0].strip()
    if ctype and ctype not in ALLOWED_MIMES:
        raise HTTPException(status_code=400, detail="Invalid MIME type. Only PNG and JPG images are accepted.")

    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit.")

    is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpg = raw.startswith(b"\xff\xd8\xff")
    if not (is_png or is_jpg):
        raise HTTPException(status_code=400, detail="Invalid image signature. File must be a genuine PNG or JPG image.")

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Corrupted or unreadable image file: {exc}")

    if img.format not in {"PNG", "JPEG"}:
        raise HTTPException(status_code=400, detail="Unsupported image format. Only PNG and JPEG are allowed.")
    w, h = img.size
    if w < 16 or h < 16 or w > 8192 or h > 8192:
        raise HTTPException(status_code=400, detail="Image dimensions must be between 16x16 and 8192x8192 pixels.")
    return img


def _run_inference_with_gradcam(img: Image.Image) -> dict:
    gray = np.asarray(img.convert("L"))
    if CFG.get("use_clahe", False):
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    clahe_rgb = Image.fromarray(gray).convert("RGB")
    x = TRANSFORM(clahe_rgb).unsqueeze(0).to(DEVICE)

    with MODEL_LOCK:
        MODEL.zero_grad(set_to_none=True)
        feat_map = MODEL.features(x)
        feat_map.retain_grad()
        pooled = MODEL.pool(feat_map).flatten(1)
        logits_type = MODEL.head_type(MODEL.drop(pooled))
        probs = logits_type.softmax(dim=1)[0]
        pred_idx = int(probs.argmax().item())
        logits_type[0, pred_idx].backward()
        grads = feat_map.grad[0].detach()
        fmap = feat_map[0].detach()
        MODEL.zero_grad(set_to_none=True)

    weights = grads.mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * fmap).sum(dim=0)).cpu().numpy()
    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam_min = float(cam.min())
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    size = int(CFG["img_size"])
    cam_resized = cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC)
    cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    base_rgb = np.asarray(clahe_rgb.resize((size, size), Image.Resampling.BILINEAR))
    overlay_rgb = np.clip(0.56 * base_rgb.astype(np.float32) + 0.44 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)

    pred_type = CFG["types"][pred_idx]
    prob_map = {t: round(float(p), 6) for t, p in zip(CFG["types"], probs.tolist())}

    return {
        "prediction": pred_type,
        "prediction_label": TYPE_LABELS.get(pred_type, pred_type),
        "confidence": round(float(probs[pred_idx].item()), 6),
        "probabilities": prob_map,
        "clahe_image": _encode_png_b64(base_rgb),
        "gradcam_image": _encode_png_b64(overlay_rgb),
    }


def _get_kb_summary(pred_type: str, stage: str) -> dict:
    spec_map = KB.get("specialist", {})
    specialist = spec_map.get(pred_type, spec_map.get("default", ""))
    return {
        "disclaimer": KB.get("disclaimer", ""),
        "treatment": KB.get("treatments", {}).get(pred_type),
        "specialist": specialist,
        "survival_5yr_pct": KB.get("survival_5yr_pct", {}).get(stage),
        "phases": KB.get("phases", {}).get(stage),
        "diet_common": KB.get("diet_principles", {}).get("common", []),
    }


def _extract_type_from_text(text: str) -> Optional[str]:
    low = text.lower()
    if "adenocarcinoma" in low or re.search(r"\badeno\b", low):
        return "adenocarcinoma"
    if "squamous" in low:
        return "squamous.cell.carcinoma"
    if "large cell" in low or "large.cell" in low:
        return "large.cell.carcinoma"
    if "benign" in low:
        return "benign"
    if "normal" in low:
        return "normal"
    return None


def _extract_stage_from_text(text: str) -> Optional[str]:
    low = text.lower()
    patterns = [
        (r"\bstage\s*(?:iv|4)\b", "IV"),
        (r"\bstage\s*(?:iii|3)\b", "III"),
        (r"\bstage\s*(?:ii|2)\b", "II"),
        (r"\bstage\s*(?:i|1)\b", "I"),
        (r"\bstage\s*none\b", "none"),
        (r"\bstage\s*unknown\b", "unknown"),
    ]
    for pat, val in patterns:
        if re.search(pat, low):
            return val
    return None


def _answer_from_kb(message: str, ctx_type: Optional[str], ctx_stage: Optional[str]) -> dict:
    q = message.strip()
    low = q.lower()
    sources: List[str] = []
    sections: List[str] = []

    mentioned_type = _extract_type_from_text(low)
    mentioned_stage = _extract_stage_from_text(low)

    active_type = mentioned_type or (ctx_type if ctx_type in KB.get("treatments", {}) else None)
    active_stage = mentioned_stage or (ctx_stage if ctx_stage in ALLOWED_STAGES else None)

    is_greeting = bool(re.fullmatch(r"(hi|hello|hey|help|topics|menu|start)[!?. ]*", low))
    wants_overview = any(k in low for k in ["what can you", "what do you know", "knowledge base", "available topics"])

    if is_greeting or wants_overview:
        return {
            "answer": (
                "I answer strictly from knowledge_base.json. Available topics:\n"
                "• Disclaimer & confirmation guidance\n"
                "• 5-year survival reference ranges (Stages I–IV; none/unknown are null)\n"
                "• Care phases by stage (Stages I–IV)\n"
                "• Treatment references by CT type (adenocarcinoma, squamous.cell.carcinoma, large.cell.carcinoma, benign, normal)\n"
                "• Specialist recommendations\n"
                "• Diet principles (common, chemo/radiation, post_surgery)\n\n"
                f"Note: {SAFETY_NOTICE}."
            ),
            "sources": ["knowledge_base.json"],
            "found": True,
        }

    # Check if user asks about unsupported concepts clearly outside knowledge_base.json
    out_of_scope_terms = [
        "small cell", "sclc", "dosage", "dose", "mg", "blood test", "cbc", "biopsy result",
        "weather", "capital", "recipe", "mri", "x-ray", "xray", "ultrasound", "pet-ct cost",
        "insurance", "hospital", "phone", "address", "prognosis in months", "predict stage",
    ]
    if any(t in low for t in out_of_scope_terms) and not any(
        k in low for k in ["diet", "treatment", "survival", "phase", "specialist", "disclaimer"]
    ):
        return {
            "answer": (
                "That information is not in knowledge_base.json. "
                "I can only answer using the reference entries inside knowledge_base.json "
                "(disclaimer, 5-year survival ranges for stages I–IV, care phases, treatments by scan type, "
                "specialist guidance, and diet principles)."
            ),
            "sources": [],
            "found": False,
        }

    if any(k in low for k in ["disclaimer", "diagnos", "accurate", "accuracy", "confirm", "medical advice", "prescription"]):
        sections.append(f"Disclaimer (knowledge_base.json): {KB['disclaimer']}")
        sources.append("disclaimer")

    if any(k in low for k in ["survival", "5-year", "5 year", "five year", "prognosis", "rate", "pct", "percentage", "chance", "outlook"]):
        surv = KB["survival_5yr_pct"]
        if active_stage:
            val = surv.get(active_stage)
            if val is None:
                sections.append(f"5-year survival (Stage {active_stage}): No percentage is listed in knowledge_base.json (value is null).")
            else:
                sections.append(f"5-year survival reference for Stage {active_stage}: {val[0]}%–{val[1]}%.")
            sources.append(f"survival_5yr_pct.{active_stage}")
        else:
            lines = [
                f"Stage {st}: {val[0]}%–{val[1]}%" if val else f"Stage {st}: null (not listed)"
                for st, val in surv.items()
            ]
            sections.append("5-year survival reference ranges in knowledge_base.json:\n• " + "\n• ".join(lines))
            sources.append("survival_5yr_pct")

    if any(k in low for k in ["phase", "phases", "step", "steps", "pathway", "timeline", "workup", "surgery", "lobectomy", "sbrt", "follow-up", "follow up", "palliative", "cost"]):
        phases_map = KB["phases"]
        if active_stage and active_stage in phases_map:
            items = [f"{name} (ref range: {lo}–{hi})" for name, lo, hi in phases_map[active_stage]]
            sections.append(f"Care phases for Stage {active_stage} (knowledge_base.json):\n• " + "\n• ".join(items))
            sources.append(f"phases.{active_stage}")
        elif active_stage in {"none", "unknown"}:
            sections.append(
                f"No care phases are listed in knowledge_base.json for Stage '{active_stage}'. "
                "Phases are only defined for Stages I, II, III, and IV."
            )
            sources.append("phases")
        else:
            summary = []
            for st, plist in phases_map.items():
                summary.append(f"Stage {st}: " + "; ".join(f"{name} ({lo}–{hi})" for name, lo, hi in plist))
            sections.append("Care phases in knowledge_base.json:\n• " + "\n• ".join(summary))
            sources.append("phases")

    if any(k in low for k in ["treat", "drug", "medicat", "chemo", "immuno", "target", "egfr", "alk", "ros1", "kras", "pd-l1", "pdl1", "osimertinib", "pembrolizumab", "therapy", "first step", "first_step", "what next", "next step"]) or (mentioned_type and not sections):
        tr_map = KB["treatments"]
        if active_type and active_type in tr_map:
            info = tr_map[active_type]
            msg = f"Treatment reference for {TYPE_LABELS.get(active_type, active_type)} ({active_type}):\n• First step: {info['first_step']}"
            if info["examples"]:
                msg += "\n• Examples:\n  - " + "\n  - ".join(info["examples"])
            else:
                msg += "\n• Examples: None listed in knowledge_base.json."
            sections.append(msg)
            sources.append(f"treatments.{active_type}")
        else:
            sections.append(
                "Please specify one of the types in knowledge_base.json (adenocarcinoma, squamous.cell.carcinoma, "
                "large.cell.carcinoma, benign, or normal), or upload a CT slice first."
            )
            sources.append("treatments")

    if any(k in low for k in ["specialist", "doctor", "oncologist", "pulmonologist", "physician", "who should", "who to see", "consult", "refer"]):
        sp_map = KB["specialist"]
        if active_type:
            sp = sp_map.get(active_type, sp_map["default"])
            sections.append(f"Recommended specialist for {TYPE_LABELS.get(active_type, active_type)}: {sp}.")
            sources.append(f"specialist.{active_type if active_type in sp_map else 'default'}")
        else:
            sections.append(
                "Specialist guidance in knowledge_base.json:\n"
                f"• normal: {sp_map['normal']}\n"
                f"• benign: {sp_map['benign']}\n"
                f"• default (cancer types): {sp_map['default']}"
            )
            sources.append("specialist")

    if any(k in low for k in ["diet", "food", "eat", "nutrition", "protein", "meal", "fruit", "vegetable", "fluid", "water", "tobacco", "alcohol", "nausea", "constipation", "fibre", "fiber", "post-surgery", "post surgery"]):
        dp = KB["diet_principles"]
        sub_matched = False
        if any(k in low for k in ["chemo", "radiation", "nausea"]):
            sections.append("Diet principles — chemo/radiation:\n• " + "\n• ".join(dp["chemo/radiation"]))
            sources.append("diet_principles.chemo/radiation")
            sub_matched = True
        if any(k in low for k in ["surgery", "post-surgery", "post surgery", "wound", "constipation", "fibre", "fiber"]):
            sections.append("Diet principles — post_surgery:\n• " + "\n• ".join(dp["post_surgery"]))
            sources.append("diet_principles.post_surgery")
            sub_matched = True
        if not sub_matched or "common" in low or "general" in low or "diet" in low or "food" in low or "eat" in low:
            sections.append("Diet principles — common:\n• " + "\n• ".join(dp["common"]))
            if not sub_matched:
                sections.append("Diet principles — chemo/radiation:\n• " + "\n• ".join(dp["chemo/radiation"]))
                sections.append("Diet principles — post_surgery:\n• " + "\n• ".join(dp["post_surgery"]))
                sources.extend(["diet_principles.common", "diet_principles.chemo/radiation", "diet_principles.post_surgery"])
            else:
                sources.append("diet_principles.common")

    # If user just typed a stage alone e.g. "stage II"
    if not sections and mentioned_stage:
        val = KB["survival_5yr_pct"].get(mentioned_stage)
        surv_txt = f"{val[0]}%–{val[1]}%" if val else "null (not listed)"
        sections.append(f"Stage {mentioned_stage} in knowledge_base.json:\n• 5-year survival reference: {surv_txt}")
        sources.append(f"survival_5yr_pct.{mentioned_stage}")
        if mentioned_stage in KB["phases"]:
            items = [f"{n} ({lo}–{hi})" for n, lo, hi in KB["phases"][mentioned_stage]]
            sections.append("• Care phases:\n  - " + "\n  - ".join(items))
            sources.append(f"phases.{mentioned_stage}")

    if not sections:
        return {
            "answer": (
                "That answer is not in knowledge_base.json. "
                "I only answer from knowledge_base.json (disclaimer, 5-year survival ranges for stages I–IV, "
                "care phases, treatments by scan type, specialist guidance, and diet principles)."
            ),
            "sources": [],
            "found": False,
        }

    return {
        "answer": "\n\n".join(sections),
        "sources": list(dict.fromkeys(sources)),
        "found": True,
    }


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    predicted_type: Optional[str] = None
    stage: Optional[str] = None


class ReportRequest(BaseModel):
    patient_name: str = Field(..., min_length=1, max_length=120)
    patient_age: int = Field(..., ge=0, le=120)
    patient_stage: str
    prediction: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    clahe_image: Optional[str] = None
    gradcam_image: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
def serve_index():
    html_path = BASE_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
def get_info():
    return {
        "safety_notice": SAFETY_NOTICE,
        "disclaimer": KB.get("disclaimer", ""),
        "architecture": CFG.get("architecture", "LungNet"),
        "img_size": CFG.get("img_size", 224),
        "use_clahe": CFG.get("use_clahe", True),
        "types": CFG.get("types", []),
        "type_labels": TYPE_LABELS,
        "stages": ["unknown", "none", "I", "II", "III", "IV"],
        "metrics": METRICS,
    }


@app.post("/api/analyze")
async def analyze_ct(
    file: UploadFile = File(...),
    patient_name: str = Form(...),
    patient_age: int = Form(...),
    patient_stage: str = Form("unknown"),
):
    name = patient_name.strip()
    if not name or len(name) > 120:
        raise HTTPException(status_code=400, detail="Patient name must be between 1 and 120 characters.")
    if patient_age < 0 or patient_age > 120:
        raise HTTPException(status_code=400, detail="Patient age must be between 0 and 120.")
    stage = patient_stage.strip()
    if stage not in ALLOWED_STAGES:
        raise HTTPException(status_code=400, detail="Stage must be one of: I, II, III, IV, none, unknown.")

    raw = await file.read()
    img = _validate_image_upload(file, raw)
    result = _run_inference_with_gradcam(img)
    kb_summary = _get_kb_summary(result["prediction"], stage)

    return {
        "safety_notice": SAFETY_NOTICE,
        "patient": {"name": name, "age": patient_age, "stage": stage},
        "storage_policy": "In-memory analysis only; uploaded image was not stored on disk.",
        **result,
        "kb_summary": kb_summary,
    }


@app.post("/api/chat")
def chat_kb(req: ChatRequest):
    return {
        "safety_notice": SAFETY_NOTICE,
        **_answer_from_kb(req.message, req.predicted_type, req.stage),
    }


@app.post("/api/report")
def download_pdf_report(req: ReportRequest):
    stage = req.patient_stage.strip()
    if stage not in ALLOWED_STAGES:
        raise HTTPException(status_code=400, detail="Invalid stage value.")
    if req.prediction not in CFG["types"]:
        raise HTTPException(status_code=400, detail="Invalid prediction class.")

    clahe_bytes = _decode_b64_png(req.clahe_image)
    gradcam_bytes = _decode_b64_png(req.gradcam_image)
    kb_summary = _get_kb_summary(req.prediction, stage)

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4 portrait

    teal = (0.05, 0.58, 0.53)
    dark = (0.08, 0.12, 0.16)
    muted = (0.36, 0.43, 0.49)
    warn_bg = (0.99, 0.93, 0.92)
    warn_fg = (0.68, 0.14, 0.14)
    panel_bg = (0.95, 0.97, 0.98)
    border = (0.82, 0.87, 0.90)

    # Top safety banner
    page.draw_rect(pymupdf.Rect(36, 28, 559, 60), color=warn_fg, fill=warn_bg, width=1.0)
    page.insert_text((46, 48), f"SAFETY NOTICE: {SAFETY_NOTICE.upper()} — FOR EDUCATIONAL / RESEARCH USE ONLY", fontsize=10, fontname="helv", color=warn_fg)

    # Title
    page.insert_text((36, 86), "LungNet CT Classification Report", fontsize=18, fontname="helv", color=dark)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page.insert_text((36, 102), f"Generated: {ts}   |   Model: {CFG['architecture']}   |   CPU Inference", fontsize=8.5, fontname="helv", color=muted)
    page.draw_line((36, 112), (559, 112), color=teal, width=1.5)

    # Patient & Prediction summary cards
    page.draw_rect(pymupdf.Rect(36, 124, 290, 206), color=border, fill=panel_bg, width=0.8)
    page.insert_text((46, 141), "PATIENT METADATA (USER ENTERED)", fontsize=8.5, fontname="helv", color=teal)
    page.insert_text((46, 159), f"Name:  {req.patient_name[:40]}", fontsize=10, fontname="helv", color=dark)
    page.insert_text((46, 176), f"Age:   {req.patient_age} years", fontsize=10, fontname="helv", color=dark)
    page.insert_text((46, 193), f"Stage: {stage}  (entered by user, not predicted)", fontsize=9.5, fontname="helv", color=dark)

    page.draw_rect(pymupdf.Rect(305, 124, 559, 206), color=border, fill=panel_bg, width=0.8)
    page.insert_text((315, 141), "MODEL CLASSIFICATION OUTPUT", fontsize=8.5, fontname="helv", color=teal)
    pred_label = TYPE_LABELS.get(req.prediction, req.prediction)
    page.insert_text((315, 162), f"Prediction: {pred_label}", fontsize=11.5, fontname="helv", color=dark)
    page.insert_text((315, 180), f"Confidence: {req.confidence * 100:.2f}%", fontsize=10.5, fontname="helv", color=teal)
    page.insert_text((315, 196), f"Raw Class:  {req.prediction}", fontsize=8.5, fontname="helv", color=muted)

    # Images section
    y = 222
    if clahe_bytes or gradcam_bytes:
        page.insert_text((36, y), "CT PREPROCESSING & GRAD-CAM EXPLAINABILITY", fontsize=9.5, fontname="helv", color=teal)
        y += 8
        if clahe_bytes:
            page.draw_rect(pymupdf.Rect(36, y, 226, y + 190), color=border, width=0.8)
            page.insert_image(pymupdf.Rect(40, y + 4, 222, y + 186), stream=clahe_bytes)
            page.insert_text((40, y + 202), "Preprocessed CLAHE Grayscale Input (224x224)", fontsize=8, fontname="helv", color=muted)
        if gradcam_bytes:
            page.draw_rect(pymupdf.Rect(246, y, 436, y + 190), color=border, width=0.8)
            page.insert_image(pymupdf.Rect(250, y + 4, 432, y + 186), stream=gradcam_bytes)
            page.insert_text((250, y + 202), "Grad-CAM Activation Overlay (EfficientNet-B0)", fontsize=8, fontname="helv", color=muted)
        y += 222

    # Class probabilities
    page.insert_text((36, y), "CLASS PROBABILITY DISTRIBUTION", fontsize=9.5, fontname="helv", color=teal)
    y += 14
    for cls_name in CFG["types"]:
        prob = float(req.probabilities.get(cls_name, 0.0))
        label = f"{TYPE_LABELS.get(cls_name, cls_name)} ({cls_name})"
        page.insert_text((36, y), label, fontsize=8.5, fontname="helv", color=dark)
        bar_x, bar_w = 240, 240
        page.draw_rect(pymupdf.Rect(bar_x, y - 8, bar_x + bar_w, y + 1), color=border, fill=(0.92, 0.94, 0.95), width=0.5)
        fill_w = max(1.0, bar_w * min(max(prob, 0.0), 1.0))
        page.draw_rect(pymupdf.Rect(bar_x, y - 8, bar_x + fill_w, y + 1), color=teal, fill=teal, width=0)
        page.insert_text((490, y), f"{prob * 100:6.2f}%", fontsize=8.5, fontname="helv", color=dark)
        y += 16

    y += 8
    page.draw_line((36, y), (559, y), color=border, width=0.8)
    y += 16

    # Knowledge base summary
    page.insert_text((36, y), "KNOWLEDGE_BASE.JSON REFERENCE SUMMARY", fontsize=9.5, fontname="helv", color=teal)
    y += 14

    def _draw_wrapped(text_str: str, x0: float, y0: float, max_w: float, size: float = 8.5, col=dark) -> float:
        rect = pymupdf.Rect(x0, y0, x0 + max_w, 780)
        rc = page.insert_textbox(rect, text_str, fontsize=size, fontname="helv", color=col)
        # Approximate line count if textbox fits
        words = text_str.split()
        approx_chars = max(1, int(max_w / (size * 0.52)))
        lines = 1
        cur = 0
        for w in words:
            if cur + len(w) + 1 > approx_chars:
                lines += 1
                cur = len(w)
            else:
                cur += len(w) + 1
        _ = rc
        return y0 + lines * (size * 1.35) + 4

    tr = kb_summary.get("treatment") or {}
    if tr:
        y = _draw_wrapped(f"First step: {tr.get('first_step', '')}", 36, y, 523)
        examples = tr.get("examples") or []
        if examples:
            y = _draw_wrapped("Reference examples: " + "; ".join(examples), 36, y, 523)

    y = _draw_wrapped(f"Specialist reference: {kb_summary.get('specialist', '')}", 36, y, 523)

    surv = kb_summary.get("survival_5yr_pct")
    if surv:
        y = _draw_wrapped(f"5-year survival reference (Stage {stage}): {surv[0]}%-{surv[1]}%", 36, y, 523)
    else:
        y = _draw_wrapped(f"5-year survival reference (Stage {stage}): Not listed (null in knowledge_base.json)", 36, y, 523)

    phases = kb_summary.get("phases")
    if phases:
        ph_txt = "; ".join(f"{n} ({lo}-{hi})" for n, lo, hi in phases)
        y = _draw_wrapped(f"Care phases (Stage {stage}): {ph_txt}", 36, y, 523)

    y = _draw_wrapped(f"Disclaimer: {KB.get('disclaimer', '')}", 36, y, 523, size=8.0, col=muted)

    # Footer
    page.draw_line((36, 796), (559, 796), color=border, width=0.8)
    page.insert_text(
        (36, 812),
        f"{SAFETY_NOTICE} | Model benchmark (143 test images): Acc {METRICS['type_accuracy']*100:.1f}%, Macro-F1 {METRICS['type_macro_f1']:.3f} | Uploads not stored.",
        fontsize=7.5,
        fontname="helv",
        color=muted,
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="lungct_research_report.pdf"'},
    )
