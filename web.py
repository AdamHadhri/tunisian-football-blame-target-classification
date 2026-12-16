import __main__
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from transformers import AutoConfig, AutoTokenizer, BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    load_safetensors = None

# ==============================================================================
# 1. Domain Constants, Video Context Mappings & Custom Picklable Classes
# ==============================================================================
CLASS_ORDER = ["players", "federation", "coach", "system", "multiple", "positive", "unclear"]

CLASS_META = {
    "players":    {"label": "Players (الملاعبية)",          "color": "#E63946", "icon": "🏃"},
    "federation": {"label": "Federation / FTF (الجامعة)",   "color": "#F4A261", "icon": "🏛️"},
    "coach":      {"label": "Coach & Staff (المدرب)",       "color": "#E76F51", "icon": "📋"},
    "system":     {"label": "State / System (المنظومة)",    "color": "#6D597A", "icon": "🏗️"},
    "multiple":   {"label": "Multiple Targets (متعدد)",     "color": "#B5179E", "icon": "🔥"},
    "positive":   {"label": "Positive Support (تشجيع)",     "color": "#2A9D8F", "icon": "💚"},
    "unclear":    {"label": "Unclear / Off-Topic (غير محدد)", "color": "#8D99AE", "icon": "❓"},
}

VID_KEYS = ["vid_corrupt", "vid_sweden", "vid_japan", "vid_post1", "vid_post2", "vid_external"]
VID_PREFIX_RE = re.compile(r"^__(vid_[a-z0-9_]+)__\s*")

VIDEO_CONTEXT_OPTIONS = {
    "vid_external": {
        "arabic_header": "[سياق عام]",
        "video_ids": [],
    },
    "vid_corrupt": {
        "arabic_header": "[سياق الفيديو: تحقيق فساد الجامعة التونسية لكرة القدم]",
        "video_ids": ["kCtvupi031Y"],
    },
    "vid_sweden": {
        "arabic_header": "[سياق الفيديو: هزيمة المنتخب التونسي أمام السويد]",
        "video_ids": ["upNMkFP1Ksk"],
    },
    "vid_japan": {
        "arabic_header": "[سياق الفيديو: إقصاء المنتخب التونسي أمام اليابان]",
        "video_ids": ["E9ON0rspW-s"],
    },
    "vid_post1": {
        "arabic_header": "[سياق الفيديو: نقاش رياضي حول المنتخب التونسي]",
        "video_ids": ["17dBcNnkqDs"],
    },
    "vid_post2": {
        "arabic_header": "[سياق الفيديو: تحليل وضعية المنتخب التونسي]",
        "video_ids": ["KnwVMtUaAvk"],
    },
}

URL_TO_VID_TAG = {
    vid_id: tag
    for tag, info in VIDEO_CONTEXT_OPTIONS.items()
    for vid_id in info["video_ids"]
}


def resolve_video_tag(url_or_id: str | None, fallback: str = "vid_external") -> str:
    if not url_or_id or pd.isna(url_or_id):
        return fallback
    s = str(url_or_id).strip()
    if s in VIDEO_CONTEXT_OPTIONS:
        return s
    for vid_id, tag in URL_TO_VID_TAG.items():
        if vid_id in s:
            return tag
    return fallback


def normalize_tunisian_arabic(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+|@\S+", " ", text)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]", "", text)
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[ىی]", "ي", text)
    text = re.sub(r"[ؤ]", "و", text)
    text = re.sub(r"[ڨگݣ]", "ق", text)
    text = re.sub(r"[پ]", "ب", text)
    text = re.sub(r"[چ]", "ج", text)
    text = re.sub(r"[ڤ]", "ف", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    text = re.sub(r"([او])\1+", r"\1", text)
    derja_rules = [
        (r"\bان\s*شاء\s*الله\b|\bانشاءالله\b|\bانشالله\b|\bنشالله\b|\bنشاله\b", "ان شاء الله"),
        (r"\bملعبيه\b|\bملاعبه\b|\bالملاعبه\b|\bاللعبين\b|\bواللعبين\b", "ملاعبيه"),
        (r"\bجورات\b|\bجوارت\b|\bالجورات\b", "جوارات"),
        (r"\bالجامعه\b|\bجمعه\b", "جامعه"),
        (r"\bلمدرب\b|\bالمدربيين\b|\bمدربين\b", "مدرب"),
        (r"\bرييس\b|\bالرايس\b|\bرايس\b|\bرءيس\b|\bرئيس\b", "ريس"),
        (r"\bكوره\b|\bالكوره\b|\bالكره\b", "كره"),
        (r"\bالجزاير\b|\bالجزاءر\b|\bجزاير\b|\bالجزائر\b", "جزاير"),
        (r"\bجنيج\b", "جنيح"),
        (r"\bلمعارف\b|\bالمعريفه\b", "معارف"),
    ]
    for pattern, repl in derja_rules:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"(?<!شا)ء", "ي", text)
    return re.sub(r"\s+", " ", text).strip()


NEGATION_EXONERATION_RE = re.compile(
    r"(?:"
    r"(?:المشكل|المشكله|العيب|اللوم|السبب)\s+(?:موش|مش|ماهوش|ما\s*هوش|ماهي|ماهيش|ليس|ليست|لا\s*يكمن)\s+(?:في|من|علي)\s+(?:[^\s،.؟!]+\s+){0,3}?(?:مدرب|ممرن|جامعه|مكتب|ملاعبيه|لاعبين)(?:\s+و\s*(?:لا\s*)?(?:ال)?(?:مدرب|ممرن|جامعه|مكتب|ملاعبيه|لاعبين))*"
    r"|(?:لا\s+(?:صبري\s+)?(?:ال)?لموشي\s+و\s*لا\s+(?:حتي\s+)?مدرب)"
    r"|(?:(?:خلينا\s+من|بعيدا\s+عن)\s+(?:فساد\s+)?(?:ال)?جامعه)"
    r"|(?:خاطيه\s+(?:ال)?مدرب)"
    r"|(?:(?:ال)?مدرب\s+(?:ما\s*عندو\s*حتي\s*ذنب|لا\s*لوم\s*عليه|لا\s*يتحمل|ما\s*ينجم\s*يغير|لا\s*يستطيع\s*فعل|شدخلو))"
    r"|(?:لا\s*تلمون\s+(?:ال)?مدرب|لا\s*ينبغي\s+القاء\s+اللوم\s+علي\s+اللاعبين\s+ولا\s+المدرب)"
    r")"
)


def strip_negated_actors(norm_text: str) -> str:
    return NEGATION_EXONERATION_RE.sub(" ", norm_text)


class TunisianFootballGazetteer(BaseEstimator, TransformerMixin):
    """Negation-aware & video-context-aware feature extractor (23 dims)."""
    def __init__(self):
        self.lexicons = {
            "players": [
                "ملاعبي", "ملاعبيه", "لاعب", "لاعبين", "جوار", "جوارات", "عابدي", "العابدي",
                "حنبعل", "مجبري", "ساسي", "فرجاني", "دحمان", "سخيري", "شامخ", "طالبي",
                "عيدوني", "سليتي", "مساكني", "بشير", "تماسيح", "دموع", "قرينتا", "مريول",
                "حارس", "هجوم", "دفاع", "يركض", "يكورو", "يكور", "مرخوف", "متخاذل",
                "عياري", "العياري", "تونكتي", "التونكتي", "عاشوري", "العاشوري", "غربي", "الغربي",
                "مستوري", "المستوري", "بن رمضان", "فاليري", "حاج محمود", "بن سليمان", "بن حميده",
            ],
            "federation": [
                "جامعه", "مكتب جامعي", "المكتب الجامعي", "جنيح", "وديع", "جري", "الجزيري",
                "جزيري", "ناصري", "شمام", "بوعزيزي", "سماسره", "عصابه", "استقاله",
                "محاسبه", "مسوولين", "رشوه", "الرابطه", "اتحاديه", "معارف", "اكتاف", "محسوبيه",
            ],
            "coach": [
                "مدرب", "ممرن", "لموشي", "مرعوش", "عوجها", "عويجها", "كعورها", "صبري",
                "بنزرتي", "طرابلسي", "رونار", "رونال", "كبير", "لكبير", "معلول", "القادري", "قادري",
                "تشكيله", "تغييرات", "تغيير", "تكتيك", "تكتيكيه", "خطه", "خطط", "احتياط",
                "اطار فني", "اختيارات", "حليلوزتش", "ناخب", "قايمه", "اكسيال", "صنتينال",
            ],
            "system": [
                "دوله", "وزاره", "وزير", "بنيه", "تحتيه", "ستاد", "ملاعب", "تكوين",
                "بطوله", "منظومه", "منضومه", "ريس", "سعيد", "قيس", "حكومه", "سلطه",
                "مشاريع", "مشروع", "اقتصاد", "قطاعات", "تسيير", "اكاديميه",
                "تعليم", "صحه", "سياسه", "نظام", "ثوره",
            ],
            "positive": [
                "برافو", "تحيا", "قلوبنا معكم", "معاكم", "هاردلك", "هارد لك", "بالتوفيق",
                "توفيق", "ان شاء الله", "ربي يفرج", "ربي يصلح", "ربي يقدر الخير", "ربي يجيب الخير",
                "تتحسن", "احسنت", "شكرا", "يعطيك الصحه", "لا تحزن", "خيرها في غيرها",
                "ساندوهم", "اخوكم", "خاوتنا", "تحيه", "ربي يوفق",
            ],
            "blame_cues": [
                "فساد", "فاسد", "فاسده", "فاشل", "فاشله", "فضيحه", "مهزله", "عار",
                "خراب", "دمرو", "حرام", "سجن", "طرد", "خور", "شلاكه", "مافيا", "سرقه", "كارثه", "مصخره",
            ],
        }
        self.feature_names_ = [
            "players_cnt", "players_hit", "federation_cnt", "federation_hit",
            "coach_cnt", "coach_hit", "system_cnt", "system_hit",
            "positive_cnt", "positive_hit", "blame_cues_cnt", "blame_cues_hit",
            "distinct_actors_mentioned", "is_multi_actor",
            "log_word_len", "is_very_short", "is_long_rant",
            *VID_KEYS,
        ]
        self._whole_word_only = {"ملاعب", "لاعب", "كبير", "جري", "سعيد", "بلاد", "نظام", "صحه", "معارف"}

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

    def transform(self, X):
        rows = []
        for raw in X:
            s_raw = "" if pd.isna(raw) else str(raw)
            m = VID_PREFIX_RE.match(s_raw)
            vtag = m.group(1) if m else "vid_external"
            vid_vec = [1.0 if vtag == vk else 0.0 for vk in VID_KEYS]

            norm = normalize_tunisian_arabic(s_raw)
            all_words = norm.split()
            active_norm = strip_negated_actors(norm)
            active_words = set(active_norm.split())

            feat = []
            actor_hits = 0
            for cat in ["players", "federation", "coach", "system", "positive", "blame_cues"]:
                target_str = active_norm if cat in ("players", "federation", "coach", "system") else norm
                target_wset = active_words if cat in ("players", "federation", "coach", "system") else set(all_words)
                cnt = sum(
                    1 for kw in self.lexicons[cat]
                    if ((kw in target_wset or f"ال{kw}" in target_wset) if kw in self._whole_word_only else kw in target_str)
                )
                feat.extend([cnt, 1 if cnt > 0 else 0])
                if cat in ("players", "federation", "coach", "system") and cnt > 0:
                    actor_hits += 1

            feat.extend([
                actor_hits,
                1 if actor_hits >= 2 else 0,
                np.log1p(len(all_words)),
                1 if len(all_words) <= 4 else 0,
                1 if len(all_words) >= 25 else 0,
                *vid_vec,
            ])
            rows.append(feat)
        return csr_matrix(np.array(rows, dtype=float))


# Register symbols on __main__ for joblib unpickling
for _sym_name, _sym_obj in [
    ("VID_KEYS", VID_KEYS),
    ("VID_PREFIX_RE", VID_PREFIX_RE),
    ("normalize_tunisian_arabic", normalize_tunisian_arabic),
    ("TunisianFootballGazetteer", TunisianFootballGazetteer),
    ("NEGATION_EXONERATION_RE", NEGATION_EXONERATION_RE),
    ("strip_negated_actors", strip_negated_actors),
]:
    setattr(__main__, _sym_name, _sym_obj)


class MultimodalBERTClassifier(BertPreTrainedModel):
    """Arabic BERT encoder with [CLS] + Masked Mean Pooling + 32d Gazetteer/Video MLP."""
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.n_gaz_feats = getattr(config, "n_gaz_feats", 23)
        self.bert = BertModel(config, add_pooling_layer=False)
        gaz_proj_dim = 32
        self.gaz_mlp = nn.Sequential(
            nn.Linear(self.n_gaz_feats, gaz_proj_dim),
            nn.LayerNorm(gaz_proj_dim),
            nn.GELU(),
        )
        fused_dim = config.hidden_size * 2 + gaz_proj_dim
        self.norm = nn.LayerNorm(fused_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.classifier = nn.Linear(fused_dim, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, gaz_feats=None, labels=None, **kwargs):
        seq = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        cls_r = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float() if attention_mask is not None else torch.ones_like(seq[..., :1])
        mean_r = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        if gaz_feats is None:
            gaz_feats = torch.zeros((seq.size(0), self.n_gaz_feats), device=seq.device, dtype=seq.dtype)
        else:
            gaz_feats = gaz_feats.to(dtype=seq.dtype)
        g_r = self.gaz_mlp(gaz_feats)

        h = self.norm(torch.cat([cls_r, mean_r, g_r], dim=-1))
        logits = torch.stack([self.classifier(dp(h)) for dp in self.dropouts], dim=0).mean(dim=0)
        loss = nn.CrossEntropyLoss(label_smoothing=0.05)(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


ENTITY_CATALOG = {
    "Sabri Lamouchi (Coach)": ["لموشي", "مرعوش", "عوجها", "عويجها", "كعورها"],
    "FTF / H. Jnayeh (Fed)": ["جنيح", "المكتب الجامعي", "مكتب جامعي"],
    "Wadie Jary (Ex-Fed)": ["وديع", "الجري"],
    "Ali Abdi (Player)": ["عابدي", "العابدي"],
    "Hannibal Mejbri (Player)": ["حنبعل", "مجبري"],
    "Ferjani Sassi (Player)": ["فرجاني", "ساسي"],
    "Aymen Dahmen (GK)": ["دحمان"],
    "Young Squad (Ayari/Gharbi)": ["عياري", "العياري", "غربي", "الغربي", "تونكتي", "عاشوري"],
    "Renard / Benzarti (Coach)": ["رونار", "رونال", "بنزرتي", "لكبير", "القادري"],
    "Ministry / State (System)": ["وزاره", "وزير", "بنيه تحتيه", "قيس", "ريس"],
}


def extract_entities(text: str) -> str:
    norm = normalize_tunisian_arabic(text)
    found = [name for name, kws in ENTITY_CATALOG.items() if any(k in norm for k in kws)]
    return ", ".join(found) if found else "General / Implicit"


# ==============================================================================
# 2. Cached Model Loader & Inference Pipeline
# ==============================================================================
@st.cache_resource(show_spinner="Loading Clean v3 Multimodal Models...")
def load_models():
    ml_path = Path("blame_attribution_model_v3.joblib")
    if not ml_path.exists():
        st.error(f"Missing `{ml_path}` in working directory.")
        st.stop()
    ml_model = joblib.load(ml_path)

    bert_dir = Path("marbert_clean_v3_model")
    if not bert_dir.exists():
        bert_dir = Path("marbert_blame_model")
        if not bert_dir.exists():
            return ml_model, None, None, None, "cpu"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(bert_dir)
    config = AutoConfig.from_pretrained(bert_dir)

    bert = MultimodalBERTClassifier(config)
    weights_file = bert_dir / "model.safetensors"
    if load_safetensors is not None:
        state_dict = load_safetensors(str(weights_file))
    else:
        state_dict = torch.load(weights_file, map_location="cpu", weights_only=True)
    bert.load_state_dict(state_dict, strict=True)
    bert.to(device).eval()

    calib_path = bert_dir / "ensemble_calibration_v3.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {}
    return ml_model, tok, bert, calib, device


def compute_gazetteer_features(tagged_texts: list[str], ml_model) -> np.ndarray:
    feats_union = ml_model.named_steps["feats"]
    gaz_pipeline = dict(feats_union.transformer_list).get("gazetteer")
    if gaz_pipeline is not None:
        return gaz_pipeline.transform(tagged_texts).toarray()

    gaz = TunisianFootballGazetteer()
    feat_matrix = gaz.fit_transform(tagged_texts).toarray()
    if feat_matrix.shape[1] < 23:
        feat_matrix = np.hstack([feat_matrix, np.zeros((feat_matrix.shape[0], 23 - feat_matrix.shape[1]))])
    return feat_matrix


def apply_calibration(logits: torch.Tensor, calib: dict, model_name: str = "MARBERTv2") -> np.ndarray:
    logits_np = logits.detach().cpu().numpy()
    cal_params = calib.get("calibration_params", {})
    if model_name not in cal_params:
        exp_l = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    params = cal_params[model_name]
    T = params.get("T", 1.2)
    log_delta_base = np.array(calib.get("log_delta_base", [0.0] * 7), dtype=np.float32)

    alpha_unclear = params.get("alpha_unclear", 0.85)
    alpha_coach = params.get("alpha_coach", 0.3)
    shift = np.zeros(7, dtype=np.float32)
    shift[6] = alpha_unclear * log_delta_base[6]  # unclear
    shift[2] = alpha_coach * log_delta_base[2]    # coach
    other_mask = np.array([i not in (2, 6) for i in range(7)], dtype=np.float32)
    shift += 0.5 * (alpha_unclear + alpha_coach) * log_delta_base * other_mask

    calibrated_logits = (logits_np + shift) / T
    probs = np.exp(calibrated_logits - np.max(calibrated_logits, axis=1, keepdims=True))
    return probs / probs.sum(axis=1, keepdims=True)


def predict_comments(
    texts: list[str],
    ml_model,
    video_tags: list[str] | None = None,
    tok=None,
    bert=None,
    calib: dict | None = None,
    device: str = "cpu",
    batch_size: int = 32,
):
    if video_tags is None:
        video_tags = ["vid_external"] * len(texts)

    # 1. Classical ML Stream (uses __vid_xxx__ prefix for TF-IDF & Gazetteer)
    tagged_texts = [f"__{vtag}__ {str(t)}" for t, vtag in zip(texts, video_tags)]
    if hasattr(ml_model, "predict_proba"):
        raw_p = ml_model.predict_proba(tagged_texts)
    else:
        margins = ml_model.decision_function(tagged_texts) * 1.8
        exp_m = np.exp(margins - np.max(margins, axis=1, keepdims=True))
        raw_p = exp_m / exp_m.sum(axis=1, keepdims=True)

    idx_map = [list(ml_model.classes_).index(c) for c in CLASS_ORDER]
    ml_probs = raw_p[:, idx_map]

    # 2. Multimodal MARBERTv2 Stream (uses Arabic topic header + 23d scaled gazetteer features)
    if tok is not None and bert is not None:
        gaz_feats = compute_gazetteer_features(tagged_texts, ml_model)
        bert_texts = [
            f"{VIDEO_CONTEXT_OPTIONS[vtag]['arabic_header']} {normalize_tunisian_arabic(t)}"
            for t, vtag in zip(texts, video_tags)
        ]

        all_logits = []
        with torch.no_grad():
            for start in range(0, len(bert_texts), batch_size):
                end = start + batch_size
                enc = tok(
                    bert_texts[start:end],
                    truncation=True,
                    padding=True,
                    max_length=192,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                enc["gaz_feats"] = torch.tensor(gaz_feats[start:end], dtype=torch.float32, device=device)
                all_logits.append(bert(**enc).logits.cpu())

        logits = torch.cat(all_logits, dim=0)
        bert_probs = apply_calibration(logits, calib or {}, "MARBERTv2")

        # 3. Log-Linear Pool Fusion
        stream_names = (calib or {}).get("stream_names", ["MARBERTv2", "Classical_v3"])
        weights = (calib or {}).get("log_linear_weights", [0.68, 0.32])

        streams, active_w = [], []
        if "MARBERTv2" in stream_names:
            streams.append(bert_probs)
            i = stream_names.index("MARBERTv2")
            active_w.append(weights[i] if i < len(weights) else 0.68)
        if "Classical_v3" in stream_names:
            streams.append(ml_probs)
            i = stream_names.index("Classical_v3")
            active_w.append(weights[i] if i < len(weights) else 0.32)

        active_w = np.array(active_w, dtype=np.float32)
        active_w /= active_w.sum()

        log_p = sum(w * np.log(np.clip(p, 1e-6, 1.0)) for w, p in zip(active_w, streams))
        probs = np.exp(log_p - np.max(log_p, axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
    else:
        bert_probs = None
        probs = ml_probs

    preds = [CLASS_ORDER[i] for i in np.argmax(probs, axis=1)]
    confs = np.max(probs, axis=1)
    return preds, confs, probs, bert_probs, ml_probs


# ==============================================================================
# 3. Streamlit UI & Dashboard
# ==============================================================================
st.set_page_config(page_title="Tunisian Football Fan Pulse", page_icon="⚽", layout="wide")

st.markdown("""
<style>
    .rtl-box {
        direction: rtl;
        text-align: right;
        font-size: 1.05rem;
        background-color: rgba(128, 128, 128, 0.08);
        padding: 12px 16px;
        border-radius: 8px;
        border-right: 4px solid #E63946;
        margin-bottom: 12px;
    }
    .target-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

ml_model, tok, bert, calib, device = load_models()
has_bert = bert is not None

with st.sidebar:
    st.header("⚙️ Model Status")
    if has_bert:
        st.success(f"**Clean v3 Multimodal Ensemble**\n\nMARBERTv2 + 23d Gazetteer + Classical ML (`{device.upper()}`)")
    else:
        st.warning("**Classical ML Fallback**\n\nTF-IDF + 23d Gazetteer")
    conf_threshold = st.slider(
        "Human Review Threshold",
        min_value=0.30,
        max_value=0.70,
        value=0.45,
        step=0.05,
        help="Predictions below this confidence score are flagged for manual review.",
    )
    st.caption("v3 Benchmark: 71.5% Accuracy on unseen test set (~80% on confident predictions).")

st.title("⚽ Tunisian Football Blame Attribution & Fan Pulse")
st.caption("NLP Sentiment & Target Attribution in Tunisian Derja (Players • Federation • Coach • System • Multiple • Positive)")

tab1, tab2 = st.tabs(["🔍 Single Comment Analyzer", "📊 Batch CSV & Fan Pulse Dashboard"])

with tab1:
    examples = [
        "المكتب الجامعي و جنيح فزدوا الكورة في تونس يلزم استقالة فورية و محاسبة",
        "ملاعبيه بلاش روح و بلاش قرينتا العابدي و ساسي يتمشاو فوق الميدان",
        "المدرب صبري عوجها غالط في التشكيلة و التغييرات متاعو متأخرة برشا",
        "المشكل موش كان في المدرب، الجامعة فاسدة و الملاعبية صفر و الوزارة راقدة",
        "تونس معندهاش ملاعب و لا بنية تحتية و لا مراكز تكوين شبان، منظومة كاملة مريضة",
        "ربي يوفق المنتخب التونسي ان شاء الله القادم افضل قلوبنا معكم",
    ]

    selected = st.selectbox("Pick an example Tunisian Derja comment (or type your own below):", ["(Custom Comment)"] + examples)
    default_txt = "" if selected == "(Custom Comment)" else selected

    comment = st.text_area("Comment Text (Arabic / Tunisian Derja):", value=default_txt, height=100, placeholder="اكتب تعليق بالدارجة التونسية هنا...")

    if st.button("Classify Comment", type="primary") and comment.strip():
        preds, confs, probs, bert_probs, ml_probs = predict_comments(
            [comment], ml_model, ["vid_external"], tok, bert, calib, device
        )
        pred_cls = preds[0]
        conf_val = float(confs[0])
        meta = CLASS_META[pred_cls]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Predicted Target**")
            st.markdown(
                f'<span class="target-badge" style="background-color:{meta["color"]};">{meta["icon"]} {meta["label"]}</span>',
                unsafe_allow_html=True,
            )
        c2.metric("Ensemble Confidence", f"{conf_val * 100:.1f}%")
        c3.metric(
            "Review Status",
            "⚠️ Needs Review" if conf_val < conf_threshold else "✅ High Confidence",
            delta=f"{(conf_val - conf_threshold) * 100:+.1f}% vs threshold",
        )

        st.divider()
        d1, d2 = st.columns([1.3, 1])
        with d1:
            st.subheader("Probability Breakdown")
            chart_data = {"Ensemble": probs[0]}
            if bert_probs is not None:
                chart_data["MARBERTv2 (Multimodal)"] = bert_probs[0]
                chart_data["Classical ML"] = ml_probs[0]
            prob_df = pd.DataFrame(chart_data, index=[CLASS_META[c]["label"] for c in CLASS_ORDER])
            st.bar_chart(prob_df)

        with d2:
            st.subheader("Linguistic Signals")
            st.markdown(f"**Detected Entities:** `{extract_entities(comment)}`")
            st.markdown("**Normalized Derja:**")
            st.markdown(f'<div class="rtl-box">{normalize_tunisian_arabic(comment)}</div>', unsafe_allow_html=True)

with tab2:
    st.markdown("Upload a CSV containing a `comment` (or `text`) column. If a `url` or `video_id` column is present, video context is mapped automatically.")
    uploaded = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded is not None:
        df_raw = pd.read_csv(uploaded)
        if "text" in df_raw.columns and "comment" not in df_raw.columns:
            df_raw = df_raw.rename(columns={"text": "comment"})

        if "comment" not in df_raw.columns:
            st.error("CSV must contain a `comment` or `text` column.")
        else:
            df_in = df_raw.dropna(subset=["comment"]).copy()
            url_col = next((c for c in ("url", "video_url", "video_id", "vid_tag") if c in df_in.columns), None)
            if url_col:
                vtags = [resolve_video_tag(v) for v in df_in[url_col]]
            else:
                vtags = ["vid_external"] * len(df_in)

            with st.spinner(f"Running Clean v3 inference on {len(df_in)} comments..."):
                preds, confs, _, _, _ = predict_comments(
                    df_in["comment"].astype(str).tolist(),
                    ml_model,
                    vtags,
                    tok,
                    bert,
                    calib,
                    device,
                )

            df_in["predicted_target"] = preds
            df_in["confidence"] = np.round(confs, 3)
            df_in["needs_review"] = df_in["confidence"] < conf_threshold
            df_in["detected_entities"] = df_in["comment"].apply(extract_entities)

            blame_mask = df_in["predicted_target"].isin(["players", "federation", "coach", "system", "multiple"])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Comments", f"{len(df_in):,}")
            k2.metric("Blame / Crisis Rate", f"{blame_mask.mean() * 100:.1f}%")
            k3.metric("Positive Support", f"{(df_in['predicted_target'] == 'positive').mean() * 100:.1f}%")
            k4.metric("Flagged for Review", f"{df_in['needs_review'].sum()} ({df_in['needs_review'].mean() * 100:.1f}%)")

            st.subheader("Target Distribution")
            dist_df = df_in["predicted_target"].value_counts().reindex(CLASS_ORDER, fill_value=0)
            st.bar_chart(dist_df)

            f1, f2 = st.columns(2)
            with f1:
                target_filter = st.multiselect("Filter by Predicted Target:", CLASS_ORDER, default=CLASS_ORDER)
            with f2:
                review_only = st.checkbox("Show only low-confidence comments needing human review")

            filtered_df = df_in[df_in["predicted_target"].isin(target_filter)]
            if review_only:
                filtered_df = filtered_df[filtered_df["needs_review"]]

            display_cols = ["comment", "predicted_target", "confidence", "detected_entities", "needs_review"]
            st.dataframe(filtered_df[display_cols], use_container_width=True, height=420)

            csv_bytes = df_in.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "⬇️ Download Enriched Predictions CSV",
                data=csv_bytes,
                file_name="fan_pulse_predictions_v3.csv",
                mime="text/csv",
            )