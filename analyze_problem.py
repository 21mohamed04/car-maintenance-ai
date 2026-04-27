"""
analyze_problem.py — v8
========================
POST /api/analyze-problem

AraBERT fine-tuned + sentence splitting للجمل اللي فيها أكتر من مشكلة.
"""

import os, re, json, logging
import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List

logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_BERT_DIR = os.path.join(_BASE_DIR, "models", "nlp", "problem_analyzer_bert")

_model     = None
_tokenizer = None
_meta      = None


# ── Schemas ───────────────────────────────────────────────
class VehicleContext(BaseModel):
    brand:   str | None = None
    model:   str | None = None
    year:    int | None = None
    mileage: int | None = None

class AnalyzeProblemRequest(BaseModel):
    problemDescription: str = Field(..., min_length=1, max_length=500)
    vehicleContext: VehicleContext | None = None

class RecommendedService(BaseModel):
    serviceId:   int
    serviceName: str
    confidence:  float

class AnalyzeProblemResponse(BaseModel):
    status:              str
    recommendedServices: List[RecommendedService] = []
    message:             str | None = None


# ── Thresholds ────────────────────────────────────────────
_CONFIDENT  = 0.60
_POSSIBLE   = 0.40
_TOP_N_MIN  = 0.25
_CLOSE_SURE = 0.35
_CLOSE_POSS = 0.20
_MAX_SVCS   = 3

_RULES = [
    (['فرامل','رج'], 'brakes'), (['فرامل','هز'], 'brakes'),
    (['فرامل','رعش'], 'brakes'), (['فرمل','رج'], 'brakes'),
    (['احتكاك','فرامل'], 'brakes'), (['صفار'], 'brakes'),
    (['صفير'], 'brakes'), (['رجه','فرمل'], 'brakes'),
    (['طف','هدي'], 'engine'), (['سحب','بنزين'], 'engine'),
    (['تقطع','ماشي'], 'engine'), (['كركب'], 'engine'),
    (['ريح','غريب'], 'exhaust'), (['ريح','شياط'], 'exhaust'),
    (['ريح','حريق'], 'exhaust'),
    (['طنين'], 'tires'), (['خبط','عجله'], 'tires'),
    (['ساعات','بتدور'], 'starting'), (['ساعات','بتشتغل'], 'starting'),
    (['100','هز'], 'alignment_balancing'), (['80','هز'], 'alignment_balancing'),
    (['رجرجه','هدي'], 'alignment_balancing'),
    (['طقطقه','الحركه'], 'suspension'),
    (['تسخن','اداء'], 'cooling'), (['صوت','يسخن'], 'cooling'),
]

# أدوات الربط اللي بتفصل بين مشكلتين
_SPLIT_PATTERN = re.compile(
    r'\s+(?:وكمان|وبرضو|وفي كمان|وفيه كمان|بالإضافة لكده|كمان بيعمل|وكذلك)\s+'
    r'|(?<=[.!؟،])\s+'
)


# ── Model loading ─────────────────────────────────────────
def _get_model():
    global _model, _tokenizer, _meta
    if _model is not None:
        return

    meta_path = os.path.join(_BERT_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"BERT model not found at: {_BERT_DIR}")

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    with open(meta_path, encoding="utf-8") as f:
        _meta = json.load(f)

    _tokenizer = AutoTokenizer.from_pretrained(_BERT_DIR)
    _model     = AutoModelForSequenceClassification.from_pretrained(_BERT_DIR)
    _model.eval()
    logger.info(f"✅ BERT loaded (v{_meta.get('version','?')}) acc={_meta.get('accuracy',0):.2%}")


# ── Preprocessing ─────────────────────────────────────────
def _normalize(text):
    for a, b in [('ة','ه'),('ى','ي'),('أ','ا'),('إ','ا'),('آ','ا'),('ئ','ي'),('ؤ','و')]:
        text = text.replace(a, b)
    return text

def _preprocess(text):
    text = _normalize(text.lower().strip())
    text = re.sub(r'[،,؟?!.]', ' ', text)
    return re.sub(r'\s+', ' ', text)

def _apply_rules(clean):
    seen, matched = set(), []
    for kws, cat in _RULES:
        if cat not in seen and all(k in clean for k in kws):
            seen.add(cat); matched.append(cat)
    return matched

def _split_sentences(text: str) -> list[str]:
    """
    "الفرامل تعمل صوت وكمان الموتور بيسخن"
    → ["الفرامل تعمل صوت", "الموتور بيسخن"]
    """
    parts = _SPLIT_PATTERN.split(text)
    return [p.strip() for p in parts if len(p.strip()) >= 5]


# ── Inference ─────────────────────────────────────────────
def _predict(clean: str) -> list[tuple[str, float]]:
    import torch
    enc = _tokenizer(
        clean, truncation=True,
        max_length=_meta.get("max_len", 64),
        return_tensors="pt"
    )
    with torch.no_grad():
        logits = _model(**enc).logits
    proba    = torch.softmax(logits, dim=-1)[0].numpy()
    id2label = _meta["id2label"]
    return sorted(
        [(id2label[str(i)], float(p)) for i, p in enumerate(proba)],
        key=lambda x: x[1], reverse=True
    )


# ── Helpers ───────────────────────────────────────────────
def _make(cat, conf) -> RecommendedService:
    s = _meta["services"][cat]
    return RecommendedService(serviceId=s["id"], serviceName=s["name"], confidence=round(conf, 3))

def _merge_unique(base: list, extras: list, max_n: int) -> list:
    seen = {s.serviceId for s in base}
    for svc in extras:
        if len(base) >= max_n: break
        if svc.serviceId not in seen:
            base.append(svc); seen.add(svc.serviceId)
    return base


# ── Single sentence analysis ──────────────────────────────
def _analyze_single(text: str) -> AnalyzeProblemResponse:
    threshold = _meta.get("confidence_threshold", _CONFIDENT)
    clean     = _preprocess(text)

    ranked = _predict(clean)
    (t1c, t1v), (t2c, t2v), (t3c, t3v) = ranked[0], ranked[1], ranked[2]
    gap12 = t1v - t2v
    gap23 = t2v - t3v

    logger.debug(f"BERT: {t1c}({t1v:.2f}) {t2c}({t2v:.2f}) {t3c}({t3v:.2f})")

    rule_cats  = _apply_rules(clean)
    extra_svcs = [
        _make(cat, 0.90)
        for cat in rule_cats
        if cat != t1c and cat != "unknown"  # ← never expose serviceId 17
    ]

    # Unknown
    if t1v < _POSSIBLE or t1c == "unknown":
        if not extra_svcs:
            return AnalyzeProblemResponse(
                status="unknown",
                message="مش قدرنا نحدد المشكلة، ممكن توضح أكتر؟"
            )
        return AnalyzeProblemResponse(
            status="possible",
            recommendedServices=extra_svcs[:_MAX_SVCS],
            message="مش متأكدين 100%، بس ده الأرجح"
        )

    # Build candidates
    model_svcs = [_make(t1c, t1v)]
    if t1v >= threshold:
        if gap12 <= _CLOSE_SURE and t2v >= _TOP_N_MIN and t2c != "unknown":
            model_svcs.append(_make(t2c, t2v))
            if gap23 <= _CLOSE_SURE and t3v >= _TOP_N_MIN and t3c != "unknown":
                model_svcs.append(_make(t3c, t3v))
    else:
        if gap12 <= _CLOSE_POSS and t2v >= _TOP_N_MIN and t2c != "unknown":
            model_svcs.append(_make(t2c, t2v))

    model_svcs = _merge_unique(model_svcs, extra_svcs, _MAX_SVCS)

    if t1v >= threshold:
        return AnalyzeProblemResponse(status="success", recommendedServices=model_svcs)

    msg = ("في أكتر من احتمال للمشكلة، التقني هيحدد بعد الفحص"
           if len(model_svcs) > 1 else "مش متأكدين 100%، بس ده الأرجح")
    return AnalyzeProblemResponse(status="possible", recommendedServices=model_svcs, message=msg)


# ── Multi-sentence: الخدمة الأساسية ──────────────────────
def _analyze(text: str) -> AnalyzeProblemResponse:
    _get_model()

    parts = _split_sentences(text)

    # جملة واحدة → المسار العادي
    if len(parts) <= 1:
        return _analyze_single(text)

    # أكتر من جملة → حلل كل جزء وادمج النتائج
    logger.info(f"Multi-sentence split → {len(parts)} parts")

    all_svcs: list[RecommendedService] = []
    seen_ids: set[int]                 = set()
    any_success                        = False
    any_possible                       = False

    for part in parts:
        result = _analyze_single(part)

        if result.status == "success":   any_success  = True
        if result.status == "possible":  any_possible = True

        for svc in result.recommendedServices:
            if svc.serviceId not in seen_ids and len(all_svcs) < _MAX_SVCS:
                all_svcs.append(svc)
                seen_ids.add(svc.serviceId)

    if not all_svcs:
        return AnalyzeProblemResponse(
            status="unknown",
            message="مش قدرنا نحدد المشكلة، ممكن توضح أكتر؟"
        )

    # status الإجمالي: success لو كل الأجزاء واضحة، possible لو في جزء غير واضح
    final_status = "success" if any_success and not any_possible else "possible"
    msg = ("في أكتر من مشكلة محتملة، التقني هيحدد بعد الفحص"
           if final_status == "possible" else None)

    return AnalyzeProblemResponse(
        status=final_status,
        recommendedServices=all_svcs,
        message=msg
    )


# ── Router ────────────────────────────────────────────────
router = APIRouter()

@router.post("/api/analyze-problem", response_model=AnalyzeProblemResponse)
async def analyze_problem(request: AnalyzeProblemRequest):
    try:
        return _analyze(request.problemDescription)
    except FileNotFoundError as e:
        logger.error(f"Model file missing: {e}")
        return JSONResponse(status_code=503, content={"error": "NLP model not loaded", "detail": str(e)})
    except Exception as e:
        logger.error(f"analyze-problem error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": "فيه مشكلة في التحليل، حاول تاني"})
