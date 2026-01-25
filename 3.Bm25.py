# 3.Bm25.py — BM25 + (옵션) Dense(E5) 2.5단계 리랭크 + 규칙 리랭크 + 캐시
import json
import os
import re
import argparse
import warnings
from copy import deepcopy
from typing import Dict, Any, List, Tuple, Optional

from tqdm import tqdm

# ---------- 필수: BM25 ----------
try:
    from rank_bm25 import BM25Okapi
except ImportError as e:
    raise SystemExit("rank_bm25가 설치되어 있지 않습니다. `pip install rank-bm25` 후 다시 실행하세요.") from e

# 선택 최적화
try:
    import numpy as _np  # type: ignore
    _HAS_NUMPY = True
except Exception:
    _HAS_NUMPY = False

# 선택: Dense 리랭커 (sentence-transformers 또는 HF AutoModel)
_HAS_ST = False
_HAS_TORCH = False
try:
    import torch
    _HAS_TORCH = True
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _HAS_ST = True
    except Exception:
        _HAS_ST = False
        from transformers import AutoTokenizer, AutoModel  # type: ignore
except Exception:
    pass


# ==================== 공통 IO ====================
def _load_json(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_json(path: str, obj: Any):
    out_dir = os.path.dirname(path) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ==================== 데이터 로드 ====================
def load_all_bugs(path: str) -> Dict[str, Dict[str, Any]]:
    data = _load_json(path)
    if isinstance(data, dict):
        return data
    elif isinstance(data, list):
        out: Dict[str, Dict[str, Any]] = {}
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            k = str(item.get("bug_id", item.get("id", i)))
            out[k] = item
        return out
    else:
        raise TypeError("all_bugs_meta_data는 dict 또는 list여야 합니다.")

def load_real_bugs(path: str) -> Dict[str, Dict[str, Any]]:
    data = _load_json(path)
    if not isinstance(data, dict):
        raise TypeError("real_bugs_by_func는 dict[func_id]->object 형태여야 합니다.")
    return data


# ==================== 토크나이즈 ====================
_token_re = re.compile(r"[A-Za-z0-9_]+")

def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return _token_re.findall(text.lower())

def uniq_keep_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ==================== 코퍼스 구성(필드 가중치) ====================
def _repeat_tokens(tokens: List[str], weight: float) -> List[str]:
    if weight <= 0 or not tokens:
        return []
    n = int(weight)
    frac = weight - n
    out = tokens * max(n, 0)
    if frac > 0:
        k = max(1, int(len(tokens) * frac))
        out += tokens[:k]
    return out

def tokens_from_bug_entry(
    entry: Dict[str, Any],
    w_buggy: float = 3.0,
    w_func: float = 0.6,
    w_susp: float = 1.2,
    w_file: float = 0.4,
    w_reason: float = 0.8,
) -> List[str]:
    toks: List[str] = []

    # 1) 핵심 라인
    toks += _repeat_tokens(tokenize(entry.get("buggy_line_content") or ""), w_buggy)

    # 2) 함수 코드 (길이 상한으로 잡음 억제)
    func = entry.get("function") or {}
    func_code = ""
    if isinstance(func, dict):
        func_code = func.get("function_before") or func.get("code") or ""
    if func_code:
        ft = tokenize(func_code)[:256]
        toks += _repeat_tokens(ft, w_func)

    # 3) suspicious nodes (top-5)
    susp = entry.get("suspicious_nodes_topk") or []
    if isinstance(susp, list):
        for node in susp[:5]:
            if not isinstance(node, dict):
                continue
            node_code = node.get("code") or ""
            toks += _repeat_tokens(tokenize(node_code)[:64], w_susp)
            reason = node.get("reason") or ""
            toks += _repeat_tokens(tokenize(reason)[:32], w_reason)

    # 4) 파일/프로젝트 메타
    file_info = entry.get("file") or {}
    if isinstance(file_info, dict):
        toks += _repeat_tokens(tokenize(file_info.get("file_name") or ""), w_file)
        toks += _repeat_tokens(tokenize(file_info.get("file_path") or ""), w_file)

    toks += _repeat_tokens(tokenize(entry.get("project_name") or ""), 0.3)

    return [t for t in toks if t]


def build_bm25_with_cache(
    all_bugs: Dict[str, Dict[str, Any]],
    cache_path: Optional[str],
    bm25_k1: float,
    bm25_b: float,
    **weights,
) -> Tuple[BM25Okapi, List[str], List[List[str]]]:
    # 간단 캐시(버그 수/k1/b만 확인)
    corpus_fp = f"{len(all_bugs)}"
    if cache_path and os.path.exists(cache_path):
        try:
            cache = _load_json(cache_path)
            if cache.get("meta", {}).get("fingerprint") == corpus_fp \
               and cache.get("meta", {}).get("k1") == bm25_k1 \
               and cache.get("meta", {}).get("b") == bm25_b:
                tokenized_corpus = cache["tokenized_corpus"]
                bug_id_list = cache["bug_id_list"]
                bm25 = BM25Okapi(tokenized_corpus, k1=bm25_k1, b=bm25_b)
                return bm25, bug_id_list, tokenized_corpus
        except Exception:
            pass

    bug_id_list: List[str] = []
    tokenized_corpus: List[List[str]] = []

    for k, v in all_bugs.items():
        doc_id = str(v.get("bug_id", v.get("id", k)))
        tokens = tokens_from_bug_entry(v, **weights)
        bug_id_list.append(doc_id)
        tokenized_corpus.append(tokens)

    if not tokenized_corpus or all(len(t) == 0 for t in tokenized_corpus):
        raise ValueError("BM25 코퍼스를 만들 수 없습니다(토큰 비어 있음).")

    bm25 = BM25Okapi(tokenized_corpus, k1=bm25_k1, b=bm25_b)

    # 캐시 저장
    if cache_path:
        try:
            _save_json(cache_path, {
                "meta": {"fingerprint": corpus_fp, "k1": bm25_k1, "b": bm25_b},
                "bug_id_list": bug_id_list,
                "tokenized_corpus": tokenized_corpus,
            })
        except Exception:
            pass

    return bm25, bug_id_list, tokenized_corpus


# ==================== 쿼리 선택/확장 ====================
def pick_query_from_func_obj(func_obj: Dict[str, Any]) -> Tuple[str, str]:
    bug_line = func_obj.get("bug_line", {}) if isinstance(func_obj, dict) else {}
    candidates = [
        ("buggy_line_content", func_obj.get("buggy_line_content")),
        ("bug_line.code", (bug_line.get("code") if isinstance(bug_line, dict) else None)),
        ("code", func_obj.get("code")),
        ("code_line", func_obj.get("code_line")),
    ]
    s_list = func_obj.get("suspicious_nodes_topk")
    if isinstance(s_list, list) and s_list:
        first = s_list[0]
        if isinstance(first, dict):
            candidates.append(("suspicious_nodes_topk[0].code", first.get("code")))
    for name, c in candidates:
        if isinstance(c, str) and c.strip():
            return c.strip(), name

    # 폴백: 상위 3개 suspicious code 이어붙이기
    if isinstance(s_list, list) and s_list:
        codes: List[str] = []
        for node in s_list[:3]:
            if isinstance(node, dict):
                code = node.get("code")
                if isinstance(code, str) and code.strip():
                    codes.append(code.strip())
        joined = " ".join(codes).strip()
        if joined:
            return joined, "suspicious_nodes_topk[:3].code_joined"
    return "", "EMPTY"


_REASON_EXPAND = [
    ("indexerror", ["index", "out", "range", "len", "range", "bounds"]),
    ("out of range", ["index", "range", "bounds", "len"]),
    ("off-by-one", ["index", "range", "len"]),
    ("keyerror", ["dict", "get", "in", "keys"]),
    ("typeerror", ["isinstance", "type", "cast"]),
    ("valueerror", ["validate", "check", "empty"]),
    ("zerodivision", ["divide", "zero", "float"]),
    ("none", ["is", "==", "null", "empty"]),
    ("empty", ["len", "==", "0"]),
    ("boundary", ["min", "max", "clip"]),
]
_CODE_CUES_EXPAND = [
    ("range(", ["index", "len"]),
    ("len(", ["index", "empty"]),
    ("[", ["index"]),
    (".get(", ["dict", "key"]),
    ("try:", ["except"]),
    ("except", ["try"]),
    ("is None", ["none"]),
    ("== None", ["none"]),
]

def expand_query_tokens(tokens: List[str], func_obj: Dict[str, Any]) -> List[str]:
    out = list(tokens)

    # reason 기반 확장
    susp = func_obj.get("suspicious_nodes_topk") or []
    reasons = []
    if isinstance(susp, list):
        for node in susp[:5]:
            if isinstance(node, dict) and isinstance(node.get("reason"), str):
                reasons.append(node["reason"].lower())
    reason_text = " ".join(reasons)
    for k, adds in _REASON_EXPAND:
        if k in reason_text:
            out += adds

    # 코드 패턴 기반 확장(쿼리/buggy_line 텍스트)
    bl = func_obj.get("buggy_line_content") or ""
    base_text = " ".join(tokens)
    for cue, adds in _CODE_CUES_EXPAND:
        if cue in bl or cue in base_text:
            out += adds
    return uniq_keep_order(out)


# ==================== 유틸 ====================
def get_current_ids(func_id: Any, func_obj: Optional[Dict[str, Any]]) -> set:
    s = {str(func_id)}
    if isinstance(func_obj, dict):
        for key in ("id", "bug_id"):
            v = func_obj.get(key)
            if v is not None:
                s.add(str(v))
    return s

def candidate_id(bug_info: Dict[str, Any], default_id: str) -> str:
    return str(bug_info.get("bug_id", bug_info.get("id", default_id)))

def top_indices_by_score(scores: List[float], top_n: int) -> List[int]:
    n = len(scores)
    if top_n >= n:
        return sorted(range(n), key=lambda i: scores[i], reverse=True)
    if _HAS_NUMPY:
        scores_np = _np.array(scores)
        idx = _np.argpartition(-scores_np, top_n - 1)[:top_n]
        return idx[_np.argsort(-scores_np[idx])].tolist()
    else:
        return sorted(range(n), key=lambda i: scores[i], reverse=True)[:top_n]

def _normalize_scores(scores: List[float]) -> List[float]:
    if not scores:
        return []
    mx = max(scores)
    mn = min(scores)
    if mx == mn:
        return [0.0 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]


# ==================== 규칙 리랭커 ====================
def _file_ext(name_or_path: Optional[str]) -> str:
    if not name_or_path:
        return ""
    base = os.path.basename(name_or_path)
    _, ext = os.path.splitext(base)
    return ext.lower()

def _token_jaccard(a: str, b: str) -> float:
    sa = set(tokenize(a))
    sb = set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def rule_rerank_candidates(
    base_list: List[Tuple[str, Dict[str, Any], float]],
    query_obj: Dict[str, Any],
    bonus_same_project: float = 0.10,
    bonus_same_ext: float = 0.05,
    bonus_token_jaccard: float = 0.5,
) -> List[Tuple[str, Dict[str, Any], float]]:
    q_proj = (query_obj.get("project_name") or "").lower()
    q_file = ""
    fi = query_obj.get("file") or {}
    if isinstance(fi, dict):
        q_file = fi.get("file_name") or fi.get("file_path") or ""
    q_ext = _file_ext(q_file)
    q_line = query_obj.get("buggy_line_content") or ""

    reranked = []
    for bug_key, bug_info, base_s in base_list:
        s = base_s
        proj = (bug_info.get("project_name") or "").lower()
        if q_proj and proj and proj == q_proj:
            s += bonus_same_project
        file_info = bug_info.get("file") or {}
        cand_file = ""
        if isinstance(file_info, dict):
            cand_file = file_info.get("file_name") or file_info.get("file_path") or ""
        if q_ext and _file_ext(cand_file) == q_ext:
            s += bonus_same_ext
        cand_line = bug_info.get("buggy_line_content") or ""
        jac = _token_jaccard(q_line, cand_line)
        s += bonus_token_jaccard * jac
        reranked.append((bug_key, bug_info, s))
    reranked.sort(key=lambda x: x[2], reverse=True)
    return reranked


# ==================== Dense 리랭커(E5) ====================
def _device_from_str(s: str) -> str:
    if s == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return s

def _l2_normalize(x: _np.ndarray, axis: int = 1) -> _np.ndarray:
    denom = _np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12
    return x / denom

def _mean_pool(last_hidden_state: "torch.Tensor", attention_mask: "torch.Tensor") -> "torch.Tensor":
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    s = (last_hidden_state * mask).sum(dim=1)
    d = mask.sum(dim=1).clamp(min=1e-9)
    return s / d

class DenseEncoder:
    """
    E5 계열 임베딩. sentence-transformers가 있으면 우선 사용.
    없으면 HF AutoModel + mean pooling.
    """
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 64):
        self.model_name = model_name
        self.device = _device_from_str(device)
        self.batch_size = max(1, int(batch_size))
        self.model = None
        self.tokenizer = None
        self._use_st = False

        if not _HAS_TORCH:
            raise RuntimeError("Dense 리랭커를 쓰려면 torch가 필요합니다.")

        if _HAS_ST:
            try:
                self.model = SentenceTransformer(model_name, device=self.device)
                self._use_st = True
            except Exception:
                warnings.warn("sentence-transformers 로드 실패, HF AutoModel로 폴백합니다.")
                self._use_st = False

        if not self._use_st:
            try:
                from transformers import AutoTokenizer, AutoModel  # type: ignore
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(self.device)
                self.model.eval()
            except Exception as e:
                raise RuntimeError(f"Dense 모델 로드 실패: {e}")

    @torch.no_grad()
    def encode(self, texts: List[str], is_query: bool = False) -> _np.ndarray:
        if not texts:
            return _np.zeros((0, 384), dtype=_np.float32)  # safe default
        # E5 권장 prefix
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + (t or "") for t in texts]

        if self._use_st:
            v = self.model.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False
            )
            return v.astype(_np.float32, copy=False)

        # HF AutoModel 경로 (mean pooling + L2 norm)
        embs = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            toks = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            out = self.model(**toks)
            pooled = _mean_pool(out.last_hidden_state, toks["attention_mask"])
            if hasattr(pooled, "to"):
                pooled = pooled.cpu()
            embs.append(pooled)
        x = torch.cat(embs, dim=0).numpy().astype(_np.float32, copy=False)
        return _l2_normalize(x, axis=1)

def _build_doc_text(entry: Dict[str, Any]) -> str:
    """Dense 인덱스에 넣을 문서 텍스트 구성(가벼운 요약)."""
    parts = []
    parts.append(entry.get("buggy_line_content") or "")
    file_info = entry.get("file") or {}
    if isinstance(file_info, dict):
        parts.append(str(file_info.get("file_name") or ""))
        parts.append(str(file_info.get("file_path") or ""))
    susp = entry.get("suspicious_nodes_topk") or []
    reasons = []
    if isinstance(susp, list):
        for node in susp[:3]:
            if isinstance(node, dict):
                r = node.get("reason")
                if isinstance(r, str) and r.strip():
                    reasons.append(r.strip())
    if reasons:
        parts.append(" | ".join(reasons))
    # 함수 본문은 너무 길어 잡음이니 상위 120 토큰만
    func = entry.get("function") or {}
    func_code = ""
    if isinstance(func, dict):
        func_code = func.get("function_before") or func.get("code") or ""
    if func_code:
        t = tokenize(func_code)[:120]
        parts.append(" ".join(t))
    return " \n ".join([p for p in parts if p])

def _build_query_text(func_obj: Dict[str, Any]) -> str:
    parts = []
    parts.append(func_obj.get("buggy_line_content") or "")
    file_info = func_obj.get("file") or {}
    if isinstance(file_info, dict):
        parts.append(str(file_info.get("file_name") or ""))
        parts.append(str(file_info.get("file_path") or ""))
    susp = func_obj.get("suspicious_nodes_topk") or []
    reasons = []
    if isinstance(susp, list):
        for node in susp[:5]:
            if isinstance(node, dict):
                r = node.get("reason")
                if isinstance(r, str) and r.strip():
                    reasons.append(r.strip())
    if reasons:
        parts.append(" | ".join(reasons))
    return " \n ".join([p for p in parts if p])

def _load_or_build_dense_corpus(
    all_bugs: Dict[str, Dict[str, Any]],
    encoder: DenseEncoder,
    bug_id_list: List[str],
    dense_cache: str,
) -> Tuple[_np.ndarray, Dict[str, int]]:
    """
    전체 코퍼스 임베딩 캐시(.npz) 로드 또는 생성.
    반환: (embeddings[N, D], id2row)
    """
    os.makedirs(os.path.dirname(dense_cache) or ".", exist_ok=True)
    if os.path.exists(dense_cache):
        try:
            data = _np.load(dense_cache, allow_pickle=True)
            ids = data["ids"].tolist()
            embs = data["embeddings"].astype(_np.float32)
            meta = json.loads(data["meta"].item())
            if meta.get("model") == encoder.model_name and ids == bug_id_list:
                id2row = {str(i): idx for idx, i in enumerate(ids)}
                return embs, id2row
        except Exception:
            warnings.warn("Dense 캐시 로드 실패. 새로 생성합니다.")

    # 새로 생성
    docs = []
    for k in bug_id_list:
        entry = all_bugs.get(k, {})
        docs.append(_build_doc_text(entry))
    embs = encoder.encode(docs, is_query=False).astype(_np.float32, copy=False)
    ids_arr = _np.array(bug_id_list, dtype=object)
    meta = _np.array(json.dumps({"model": encoder.model_name}), dtype=object)
    _np.savez_compressed(dense_cache, embeddings=embs, ids=ids_arr, meta=meta)
    id2row = {str(i): idx for idx, i in enumerate(bug_id_list)}
    return embs, id2row

def dense_rerank_over_m(
    base_idxs: List[int],
    bug_id_list: List[str],
    bm25_norm_scores: List[float],
    all_bugs: Dict[str, Dict[str, Any]],
    encoder: DenseEncoder,
    dense_corpus: _np.ndarray,
    id2row: Dict[str, int],
    func_obj: Dict[str, Any],
    dense_weight: float = 0.6,
) -> List[Tuple[str, Dict[str, Any], float]]:
    """
    BM25 상위 M 후보들에 대해 Dense 점수와 결합.
    결합: final = (1-dense_weight)*bm25_norm + dense_weight*sim_norm
    """
    # 쿼리 임베딩
    q_text = _build_query_text(func_obj)
    q_emb = encoder.encode([q_text], is_query=True)  # (1, D)
    q = q_emb[0:1]  # (1,D)

    # 후보 코사인 유사도 (임베딩 L2 정규화되어 있음 → dot == cosine)
    c_rows = []
    for i in base_idxs:
        bid = bug_id_list[i]
        row = id2row.get(bid, None)
        if row is None:
            # 캐시에 없으면 on-the-fly 임베딩
            cand_text = _build_doc_text(all_bugs.get(bid, {}))
            v = encoder.encode([cand_text], is_query=False)[0]
            if v.ndim == 1:
                v = v.reshape(1, -1)
            sim = float((_np.dot(q, v.T))[0][0])
            c_rows.append(sim)
            continue
        v = dense_corpus[row:row+1]  # (1,D)
        sim = float((_np.dot(q, v.T))[0][0])  # cosine
        c_rows.append(sim)

    # Dense sim 정규화 (per-query min-max → 0..1)
    sim_norm = _normalize_scores(c_rows)

    # 결합 점수
    out: List[Tuple[str, Dict[str, Any], float]] = []
    for rank_idx, idx in enumerate(base_idxs):
        bid = bug_id_list[idx]
        info = all_bugs.get(bid, {})
        bm = bm25_norm_scores[rank_idx]
        ds = sim_norm[rank_idx]
        final = (1.0 - dense_weight) * bm + dense_weight * ds
        out.append((bid, info, final))
    # 결합 점수 기준 정렬
    out.sort(key=lambda x: x[2], reverse=True)
    return out


# ==================== 메인 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all_bugs", default="./all_bugs_meta_data.json",
                        help="코퍼스(all bugs) JSON 경로 (dict 또는 list 허용)")
    parser.add_argument("--real_bugs", default="./Results/2.LLM_Analyzed_Results.json",
                        help="실제 버그(by func) JSON 경로 (dict[func_id]->object)")
    parser.add_argument("--out", default="./Results/3.BM25Result.json",
                        help="출력 파일(JSON)")

    # ---- 권장 튜닝 기본값 ----
    parser.add_argument("--topk", type=int, default=10, help="최종 상위 후보 개수")
    parser.add_argument("--stage_topm", type=int, default=200, help="1단계 BM25 상위 M(리랭크 전에)")
    parser.add_argument("--bm25_k1", type=float, default=1.6, help="BM25 k1")
    parser.add_argument("--bm25_b", type=float, default=0.7, help="BM25 b")
    parser.add_argument("--corpus_cache", default="./Results/cache/bm25_corpus_cache.json",
                        help="BM25 코퍼스 토큰 캐시(JSON)")

    # 필드 가중치
    parser.add_argument("--w_buggy", type=float, default=3.0, help="buggy_line_content 가중치")
    parser.add_argument("--w_func", type=float, default=0.6, help="function_before/code 가중치")
    parser.add_argument("--w_susp", type=float, default=1.2, help="suspicious_nodes_topk.code 가중치")
    parser.add_argument("--w_reason", type=float, default=0.8, help="suspicious_nodes_topk.reason 가중치")
    parser.add_argument("--w_file", type=float, default=0.4, help="파일명/경로 가중치")

    # 쿼리 확장/규칙 리랭크
    parser.add_argument("--no_expand", action="store_true", help="쿼리 확장 비활성화")
    parser.add_argument("--bonus_same_project", type=float, default=0.10, help="동일 프로젝트 보너스")
    parser.add_argument("--bonus_same_ext", type=float, default=0.05, help="동일 확장자 보너스")
    parser.add_argument("--bonus_token_jaccard", type=float, default=0.5, help="버그라인 토큰 자카드 가중치")

    # ---- Dense 리랭커 옵션 (기본: 활성화) ----
    parser.add_argument("--dense_enable", action="store_true", default=True, help="Dense(E5) 리랭크 사용")
    parser.add_argument("--dense_model", default="intfloat/e5-small-v2", help="E5 계열 임베딩 모델 이름 또는 로컬 경로")
    parser.add_argument("--dense_device", default="auto", choices=["auto", "cpu", "cuda"], help="임베딩 장치")
    parser.add_argument("--dense_batch", type=int, default=64, help="임베딩 배치 사이즈")
    parser.add_argument("--dense_cache", default="./Results/cache/dense_e5_small_v2.npz",
                        help="Dense 코퍼스 임베딩 캐시(.npz)")
    parser.add_argument("--dense_weight", type=float, default=0.6,
                        help="결합 가중치: final=(1-w)*bm25_norm + w*dense_norm")

    args = parser.parse_args()

    # 데이터 로드
    all_bugs = load_all_bugs(args.all_bugs)
    real_bugs_by_func = load_real_bugs(args.real_bugs)

    # BM25 빌드(+캐시)
    bm25, bug_id_list, _ = build_bm25_with_cache(
        all_bugs, cache_path=args.corpus_cache,
        bm25_k1=args.bm25_k1, bm25_b=args.bm25_b,
        w_buggy=args.w_buggy, w_func=args.w_func,
        w_susp=args.w_susp, w_file=args.w_file, w_reason=args.w_reason
    )

    # Dense 준비(옵션)
    encoder = None
    dense_corpus = None
    id2row = None
    dense_ready = False
    if args.dense_enable:
        if not _HAS_TORCH:
            warnings.warn("torch가 없어 Dense 리랭크를 비활성화합니다.")
        else:
            try:
                encoder = DenseEncoder(args.dense_model, device=args.dense_device, batch_size=args.dense_batch)
                dense_corpus, id2row = _load_or_build_dense_corpus(all_bugs, encoder, bug_id_list, args.dense_cache)
                dense_ready = True
            except Exception as e:
                warnings.warn(f"Dense 리랭커 초기화 실패: {e}\nBM25+규칙 리랭크만 사용합니다.")

    final_results: Dict[str, Any] = {}
    it = tqdm(list(real_bugs_by_func.items()), desc="BM25 + Dense ReRank", disable=False)

    for func_id, func_obj in it:
        out_obj = deepcopy(func_obj if isinstance(func_obj, dict) else {})

        query_text, source = pick_query_from_func_obj(func_obj if isinstance(func_obj, dict) else {})
        base_tokens = tokenize(query_text)
        if not args.no_expand:
            base_tokens = expand_query_tokens(base_tokens, func_obj if isinstance(func_obj, dict) else {})
        tokenized_query = base_tokens

        top_jsons: List[Dict[str, Any]] = []
        if tokenized_query:
            raw_scores = bm25.get_scores(tokenized_query).tolist()

            # 1단계: BM25 상위 M 추출
            M = max(args.topk, args.stage_topm)
            idxs = top_indices_by_score(raw_scores, M)

            # 0~1 정규화 후 베이스 리스트 구성
            raw_sel = [raw_scores[i] for i in idxs]
            raw_norm = _normalize_scores(raw_sel)

            base_list: List[Tuple[str, Dict[str, Any], float]] = []
            for rank_idx, idx in enumerate(idxs):
                bug_key = bug_id_list[idx]
                bug_info = all_bugs.get(bug_key, {})
                base_list.append((bug_key, bug_info, raw_norm[rank_idx]))

            # 자기 자신 제외 셋
            current_ids = get_current_ids(func_id, func_obj if isinstance(func_obj, dict) else None)

            # 2.5단계: Dense 결합 리랭크 (가능하면)
            if dense_ready and encoder is not None and dense_corpus is not None and id2row is not None:
                # BM25 top-M의 인덱스로 dense 결합
                dense_combined = dense_rerank_over_m(
                    base_idxs=idxs,
                    bug_id_list=bug_id_list,
                    bm25_norm_scores=raw_norm,
                    all_bugs=all_bugs,
                    encoder=encoder,
                    dense_corpus=dense_corpus,
                    id2row=id2row,
                    func_obj=func_obj if isinstance(func_obj, dict) else {},
                    dense_weight=args.dense_weight,
                )
            else:
                dense_combined = base_list  # Dense 불가 시 그대로

            # 3단계: 규칙 리랭크(프로젝트/확장/자카드)
            reranked = rule_rerank_candidates(
                dense_combined, query_obj=func_obj if isinstance(func_obj, dict) else {},
                bonus_same_project=args.bonus_same_project,
                bonus_same_ext=args.bonus_same_ext,
                bonus_token_jaccard=args.bonus_token_jaccard,
            )

            # 결과 구성(자기 자신/중복 제거)
            seen_ids = set()
            for bug_key, bug_info, score2 in reranked:
                cand_id_val = candidate_id(bug_info, bug_key)
                if cand_id_val in current_ids:
                    continue
                if cand_id_val in seen_ids:
                    continue
                seen_ids.add(cand_id_val)

                file_name = None
                file_path = None
                file_info = bug_info.get("file")
                if isinstance(file_info, dict):
                    file_name = file_info.get("file_name")
                    file_path = file_info.get("file_path")

                top_jsons.append({
                    "id": cand_id_val,
                    "project_name": bug_info.get("project_name"),
                    "buggy_line_content": bug_info.get("buggy_line_content"),
                    "function": bug_info.get("function"),
                    "file_name": file_name,
                    "file_path": file_path,
                    "score_reranked": float(score2),  # 최종 점수
                })
                if len(top_jsons) >= args.topk:
                    break
        else:
            # 쿼리가 비었으면 빈 결과
            pass

        out_obj["bm25"] = {
            "code_line": query_text,
            "code_line_source": source,
            "expanded_tokens": tokenized_query,
            "topk": args.topk,
            "top": top_jsons,
            "params": {
                "k1": args.bm25_k1, "b": args.bm25_b,
                "weights": {
                    "w_buggy": args.w_buggy, "w_func": args.w_func,
                    "w_susp": args.w_susp, "w_reason": args.w_reason, "w_file": args.w_file
                },
                "stage_topm": args.stage_topm,
                "no_expand": bool(args.no_expand),
                "bonus_same_project": args.bonus_same_project,
                "bonus_same_ext": args.bonus_same_ext,
                "bonus_token_jaccard": args.bonus_token_jaccard,
                "dense": {
                    "enabled": bool(args.dense_enable and dense_ready),
                    "model": args.dense_model,
                    "weight": args.dense_weight,
                    "cache": args.dense_cache,
                }
            }
        }
        final_results[str(func_id)] = out_obj

    _save_json(args.out, final_results)
    print(f"Saved: {args.out}")
    print(f"Funcs: {len(final_results)}")


if __name__ == "__main__":
    main()