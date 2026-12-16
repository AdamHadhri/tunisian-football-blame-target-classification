import __main__
import re
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

# For loading safetensors model
try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    load_safetensors = None

# --- 1. Required Definitions for Loading Notebook Joblib Pipeline ---
# Video context constants (referenced by fitted TunisianFootballGazetteer in joblib model)
VID_KEYS = ["vid_corrupt", "vid_sweden", "vid_japan", "vid_post1", "vid_post2", "vid_external"]
VID_PREFIX_RE = re.compile(r"^__(vid_[a-z0-9_]+)__\s*")

# Also register on __main__ for joblib unpickling
__main__.VID_KEYS = VID_KEYS
__main__.VID_PREFIX_RE = VID_PREFIX_RE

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
        (r"\bملعبيه\b|\bملاعبه\b|\bالملاعبه\b", "ملاعبيه"),
        (r"\bجورات\b|\bجوارت\b|\bالجورات\b", "جوارات"),
        (r"\bالجامعه\b|\bجمعه\b", "جامعه"),
        (r"\bلمدرب\b|\bالمدربيين\b|\bمدربين\b", "مدرب"),
        (r"\bرييس\b|\bالرايس\b|\bرايس\b|\bرءيس\b|\bرئيس\b", "ريس"),
        (r"\bكوره\b|\bالكوره\b|\bالكره\b", "كره"),
        (r"\bالجزاير\b|\bالجزاءر\b|\bجزاير\b|\bالجزائر\b", "جزاير"),
    ]
    for pattern, repl in derja_rules:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"(?<!شا)ء", "ي", text)
    return re.sub(r"\s+", " ", text).strip()


# Negation-aware actor exoneration (matches notebook exactly)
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
    """Removes clauses that explicitly exonerate an actor before counting blame hits."""
    return NEGATION_EXONERATION_RE.sub(" ", norm_text)


class TunisianFootballGazetteer(BaseEstimator, TransformerMixin):
    """Negation-aware & video-context-aware feature extractor (17 domain/length signals + 6 video indicators = 23 dims)."""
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


# Register custom symbols on __main__ so Streamlit can unpickle notebook models
__main__.normalize_tunisian_arabic = normalize_tunisian_arabic
__main__.TunisianFootballGazetteer = TunisianFootballGazetteer
__main__.NEGATION_EXONERATION_RE = NEGATION_EXONERATION_RE
__main__.strip_negated_actors = strip_negated_actors


# --- MultimodalBERTClassifier (matches notebook's custom architecture) ---
import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput


class MultimodalBERTClassifier(BertPreTrainedModel):
    """Arabic BERT encoder with [CLS] + Masked Mean Pooling (1536d) + 32d Gazetteer/Video MLP & 5-Head Multi-Sample Dropout."""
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

CLASS_ORDER = ["players", "federation", "coach", "system", "multiple", "positive", "unclear"]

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


# --- 2. Cached Model Loader (Clean v3: Multimodal MARBERTv2 + Classical Ensemble) ---
@st.cache_resource
def load_models():
    ml_model = joblib.load("blame_attribution_model_v3.joblib")

    # Load Clean v3 Multimodal MARBERTv2
    bert_dir = Path("marbert_clean_v3_model")
    if not bert_dir.exists():
        # Fallback to old model directory
        bert_dir = Path("marbert_blame_model")
        if not bert_dir.exists():
            return ml_model, None, None, None, None

    import torch
    from transformers import AutoTokenizer, AutoConfig

    tok = AutoTokenizer.from_pretrained(bert_dir)
    config = AutoConfig.from_pretrained(bert_dir)

    # Load custom MultimodalBERTClassifier architecture
    bert = MultimodalBERTClassifier(config)
    if load_safetensors is not None:
        state_dict = load_safetensors(bert_dir / "model.safetensors")
    else:
        state_dict = torch.load(bert_dir / "model.safetensors", map_location="cpu", weights_only=True)
    bert.load_state_dict(state_dict, strict=True)
    bert.eval()

    # Load ensemble calibration config
    calib_path = bert_dir / "ensemble_calibration_v3.json"
    if calib_path.exists():
        with open(calib_path, "r", encoding="utf-8") as f:
            calib = json.load(f)
    else:
        calib = None

    return ml_model, tok, bert, calib, config


def compute_gazetteer_features(texts, ml_model):
    """Compute 23-dim gazetteer features using the fitted gazetteer from the classical model."""
    # Extract the fitted gazetteer pipeline from the classical model's FeatureUnion
    feats_union = ml_model.named_steps['feats']
    gaz_pipeline = None
    for name, trans in feats_union.transformer_list:
        if name == 'gazetteer':
            gaz_pipeline = trans
            break
    
    if gaz_pipeline is None:
        # Fallback: create a basic gazetteer (should not happen with v3 model)
        gaz = TunisianFootballGazetteer()
        gaz.fit(texts)
        if not hasattr(gaz, 'lexicons'):
            gaz.lexicons = {
                "players": ["عابدي", "العابدي", "حنبعل", "مجبري", "فرجاني", "ساسي", "دحمان", "عياري", "العياري", "غربي", "الغربي", "تونكتي", "عاشوري", "بن حميده"],
                "federation": ["جنيح", "المكتب الجامعي", "مكتب جامعي", "وديع", "الجري", "جامعة", "الجامعة"],
                "coach": ["لموشي", "مرعوش", "عوجها", "عويجها", "كعورها", "صبر", "صبري", "رونار", "رونال", "بنزرتي", "لكبير", "القادري", "مدرب", "تشكيلة", "تغيير"],
                "system": ["وزاره", "وزير", "بنيه تحتيه", "قيس", "ريس", "ملاعب", "بنية", "مراكز", "تكوين", "منظومة"],
                "positive": ["ان شاء الله", "انشاءالله", "نشالله", "رب يوفق", "مبارك", "تهانينا", "فوز", "انتصار"],
                "blame_cues": ["فساد", "فاسد", "فاشل", "فضيحه", "مهزله", "عار", "خراب", "حرام", "سجن"],
            }
        feat_matrix = gaz.transform(texts).toarray()
        # Pad to 23 dims if needed (add 6 video indicator zeros)
        if feat_matrix.shape[1] < 23:
            padding = np.zeros((feat_matrix.shape[0], 23 - feat_matrix.shape[1]))
            feat_matrix = np.hstack([feat_matrix, padding])
        return feat_matrix
    
    # Use the fitted gazetteer pipeline (includes MaxAbsScaler)
    # The gazetteer expects raw texts with video tags (format: __vid_xxx__ text).
    # Since we don't have URLs, we prepend the default "vid_external" tag.
    tagged_texts = [f"__vid_external__ {str(t)}" for t in texts]
    feat_matrix = gaz_pipeline.transform(tagged_texts).toarray()
    return feat_matrix


def apply_calibration(logits, calib, model_name="MARBERTv2"):
    """Apply temperature scaling and prior shift calibration (matches notebook)."""
    if calib is None or model_name not in calib.get("calibration_params", {}):
        # Default: just temperature scaling with T=1
        return torch.softmax(logits, dim=-1).numpy()

    params = calib["calibration_params"][model_name]
    T = params.get("T", 1.2)
    log_delta_base = np.array(calib.get("log_delta_base", [0]*7), dtype=np.float32)

    # Build prior shift
    alpha_unclear = params.get("alpha_unclear", 0.85)
    alpha_coach = params.get("alpha_coach", 0.3)
    shift = np.zeros(7, dtype=np.float32)
    shift[6] = alpha_unclear * log_delta_base[6]  # unclear
    shift[2] = alpha_coach * log_delta_base[2]    # coach
    other_mask = np.array([i not in (2, 6) for i in range(7)], dtype=np.float32)
    shift += 0.5 * (alpha_unclear + alpha_coach) * log_delta_base * other_mask

    # Apply calibration: softmax((logits + shift) / T)
    calibrated_logits = (logits.numpy() + shift) / T
    probs = np.exp(calibrated_logits - np.max(calibrated_logits, axis=1, keepdims=True))
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    return probs


def predict_comments(texts, ml_model, tok=None, bert=None, calib=None, config=None):
    # Support both LogisticRegression (.predict_proba) and older LinearSVC (.decision_function)
    if hasattr(ml_model, "predict_proba"):
        raw_p = ml_model.predict_proba(texts)
    else:
        margins = ml_model.decision_function(texts) * 1.8
        exp_m = np.exp(margins - np.max(margins, axis=1, keepdims=True))
        raw_p = exp_m / np.sum(exp_m, axis=1, keepdims=True)

    # Prepare texts with video tag for classical model (TF-IDF vectorizers were trained on tagged texts)
    tagged_texts = [f"__vid_external__ {str(t)}" for t in texts]

    # Classical ML prediction (with video tag)
    if hasattr(ml_model, "predict_proba"):
        raw_p = ml_model.predict_proba(tagged_texts)
    else:
        margins = ml_model.decision_function(tagged_texts) * 1.8
        exp_m = np.exp(margins - np.max(margins, axis=1, keepdims=True))
        raw_p = exp_m / np.sum(exp_m, axis=1, keepdims=True)

    # Map ML model classes to CLASS_ORDER
    idx_map = [list(ml_model.classes_).index(c) for c in CLASS_ORDER]
    ml_probs = raw_p[:, idx_map]

    # If Multimodal MARBERTv2 exists, compute its predictions with gazetteer features
    if tok is not None and bert is not None and calib is not None:
        import torch

        # Compute gazetteer features (23-dim) using fitted gazetteer from classical model
        gaz_feats = compute_gazetteer_features(texts, ml_model)
        gaz_feats_tensor = torch.tensor(gaz_feats, dtype=torch.float32)

        # Prepare context-aware texts for BERT (attach video tag as in notebook)
        prep_texts = tagged_texts  # Use same tagged texts

        with torch.no_grad():
            enc = tok(prep_texts, truncation=True, padding=True, max_length=192, return_tensors="pt")
            enc["gaz_feats"] = gaz_feats_tensor
            outputs = bert(**enc)
            logits = outputs.logits

        # Apply calibration
        bert_probs = apply_calibration(logits, calib, "MARBERTv2")

        # Ensemble: Log-Linear Pool with weights from calibration config
        # Default weights: MARBERTv2=0.55, Classical=0.25 (CAMeL-BERT-Mix not available in app)
        stream_names = calib.get("stream_names", ["MARBERTv2", "Classical_v3"])
        weights = calib.get("log_linear_weights", [0.55, 0.25])

        # Normalize weights to sum to 1 for available streams
        available_streams = []
        available_weights = []
        if "MARBERTv2" in stream_names:
            available_streams.append(bert_probs)
            idx = stream_names.index("MARBERTv2")
            available_weights.append(weights[idx] if idx < len(weights) else 0.55)
        if "Classical_v3" in stream_names:
            available_streams.append(ml_probs)
            idx = stream_names.index("Classical_v3")
            available_weights.append(weights[idx] if idx < len(weights) else 0.25)

        # Renormalize weights
        available_weights = np.array(available_weights, dtype=np.float32)
        available_weights = available_weights / available_weights.sum()

        # Log-linear pooling
        log_p = sum(w * np.log(np.clip(p, 1e-6, 1.0)) for w, p in zip(available_weights, available_streams))
        probs = np.exp(log_p - np.max(log_p, axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
    else:
        probs = ml_probs

    preds = [CLASS_ORDER[i] for i in np.argmax(probs, axis=1)]
    confs = np.max(probs, axis=1)
    return preds, confs, probs


# --- 3. Streamlit UI ---
st.set_page_config(page_title="Tunisian Football Fan Pulse", page_icon="⚽", layout="wide")
st.title("⚽ Tunisian Football Blame Attribution & Fan Pulse")

ml_model, tok, bert, calib, config = load_models()
has_bert = bert is not None
mode_label = "Clean v3 Ensemble (Multimodal MARBERTv2 + Classical ML)" if has_bert else "Classical ML Only (TF-IDF + Gazetteer)"
st.caption(f"Active Engine: **{mode_label}**")

tab1, tab2 = st.tabs(["🔍 Single Comment Tester", "📊 Batch CSV & Fan Pulse Dashboard"])

with tab1:
    examples = [
        "المكتب الجامعي و جنيح فزدوا الكورة في تونس يلزم استقالة فورية و محاسبة",
        "ملاعبيه بلاش روح و بلاش قرينتا العابدي و ساسي يتمشاو فوق الميدان",
        "المدرب صبري عوجها غالط في التشكيلة و التغييرات متاعو متأخرة برشا",
        "المشكل موش كان في المدرب، الجامعة فاسدة و الملاعبية صفر و الوزارة راقدة",
        "تونس معندهاش ملاعب و لا بنية تحتية و لا مراكز تكوين شبان، منظومة كاملة مريضة",
        "ربي يوفق المنتخب التونسي ان شاء الله القادم افضل قلوبنا معكم",
    ]
    selected = st.selectbox("Pick an example Tunisian Derja comment (or type your own below):", ["(Custom)"] + examples)
    default_txt = "" if selected == "(Custom)" else selected
    comment = st.text_area("Enter Comment (Arabic / Tunisian Derja):", value=default_txt, height=100)

    if st.button("Classify Comment", type="primary") and comment.strip():
        preds, confs, probs = predict_comments([comment], ml_model, tok, bert, calib, config)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Target", preds[0].upper())
        c2.metric("Confidence", f"{confs[0]*100:.1f}%")
        c3.metric("Needs Human Review?", "Yes (<45%)" if confs[0] < 0.45 else "No")

        st.write("**Detected Entities:**", extract_entities(comment))
        st.write("**Normalized Derja:**", f"`{normalize_tunisian_arabic(comment)}`")

        prob_df = pd.DataFrame({"Class": CLASS_ORDER, "Probability": probs[0]}).set_index("Class")
        st.bar_chart(prob_df)

with tab2:
    uploaded = st.file_uploader("Upload a CSV with a `comment` or `text` column:", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded).rename(columns={"text": "comment"}).dropna(subset=["comment"])
        preds, confs, _ = predict_comments(df_in["comment"].tolist(), ml_model, tok, bert, calib, config)
        df_in["predicted_target"] = preds
        df_in["confidence"] = confs.round(3)
        df_in["needs_review"] = df_in["confidence"] < 0.45
        df_in["detected_entities"] = df_in["comment"].apply(extract_entities)

        blame_mask = df_in["predicted_target"].isin(["players", "federation", "coach", "system", "multiple"])
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Comments", len(df_in))
        k2.metric("Crisis / Blame Rate", f"{blame_mask.mean()*100:.1f}%")
        k3.metric("Positive Support Rate", f"{(df_in['predicted_target'] == 'positive').mean()*100:.1f}%")

        st.bar_chart(df_in["predicted_target"].value_counts())
        st.dataframe(df_in[["comment", "predicted_target", "confidence", "detected_entities", "needs_review"]], use_container_width=True)

        csv_bytes = df_in.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button("⬇️ Download Enriched CSV", data=csv_bytes, file_name="fan_pulse_predictions.csv", mime="text/csv")