# analyzer_v3.py
import argparse
import ast
import json
import os
import re
import random
import time
import hashlib
from typing import Any, Dict, List, Optional

import numpy as np
import unicodedata

# LLM/딥러닝
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

# ast.unparse 폴백용
try:
    import astunparse  # type: ignore
except Exception:
    astunparse = None


# ==================== 공통 유틸 ====================

def set_global_determinism(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True  # type: ignore
        torch.backends.cudnn.benchmark = False     # type: ignore
    except Exception:
        pass


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="replace")).hexdigest()


# ==================== AST 유틸 ====================

def safe_unparse(node: ast.AST, source: Optional[str] = None) -> str:
    """ast.unparse -> astunparse.unparse -> ast.get_source_segment 순 폴백."""
    try:
        if hasattr(ast, "unparse"):
            return ast.unparse(node).strip()  # type: ignore[attr-defined]
    except Exception:
        pass
    if astunparse is not None:
        try:
            return astunparse.unparse(node).strip()
        except Exception:
            pass
    if source is not None:
        try:
            seg = ast.get_source_segment(source, node)
            if seg:
                return seg.strip()
        except Exception:
            pass
    return type(node).__name__


def ast_to_dict_limited(node: ast.AST, max_depth: int = 2, _depth: int = 0) -> Any:
    """AST를 dict로 변환하되 깊이 제한으로 JSON 폭주 방지."""
    if node is None:
        return None
    if _depth >= max_depth:
        return {"_type": type(node).__name__}
    result = {"_type": type(node).__name__}
    for field in getattr(node, "_fields", ()):
        value = getattr(node, field, None)
        if isinstance(value, list):
            result[field] = [
                ast_to_dict_limited(v, max_depth, _depth + 1) if isinstance(v, ast.AST) else v
                for v in value[:10]
            ]
        elif isinstance(value, ast.AST):
            result[field] = ast_to_dict_limited(value, max_depth, _depth + 1)
        else:
            if isinstance(value, (str, bytes)):
                result[field] = str(value)[:120]
            else:
                result[field] = value
    return result


def extract_suspicious_nodes_with_ast(function_code: str, max_depth: int = 2) -> List[Dict[str, Any]]:
    """의심 노드+서브트리 요약 JSON 추출(깊이 제한)."""
    class NodeVisitor(ast.NodeVisitor):
        def __init__(self, src: str):
            self.src = src
            self.nodes: List[Dict[str, Any]] = []

        def add(self, node, nodetype):
            # [수정] 각 노드에 고유한 순차 ID (node_id)를 부여합니다.
            self.nodes.append({
                "type": nodetype,
                "line": getattr(node, "lineno", None),
                "code": safe_unparse(node, self.src),
                "ast_subtree_json": ast_to_dict_limited(node, max_depth=max_depth),
                "node_id": len(self.nodes)  # <-- 이 줄이 추가되었습니다!
            })

        def visit_For(self, node): self.add(node, "For"); self.generic_visit(node)
        def visit_If(self, node): self.add(node, "If"); self.generic_visit(node)
        def visit_While(self, node): self.add(node, "While"); self.generic_visit(node)
        def visit_Call(self, node): self.add(node, "Call"); self.generic_visit(node)
        def visit_Assign(self, node): self.add(node, "Assign"); self.generic_visit(node)
        def visit_Return(self, node): self.add(node, "Return"); self.generic_visit(node)
        def visit_With(self, node): self.add(node, "With"); self.generic_visit(node)
        def visit_Try(self, node): self.add(node, "Try"); self.generic_visit(node)
        def visit_ExceptHandler(self, node): self.add(node, "ExceptHandler"); self.generic_visit(node)

    try:
        tree = ast.parse(function_code)
    except Exception as e:
        return [{"error": f"AST parsing failed: {e}"}]
    visitor = NodeVisitor(function_code)
    visitor.visit(tree)
    return visitor.nodes

def get_code_context(source: str, lineno: Optional[int], window: int = 3) -> str:
    lines = source.splitlines()
    if lineno is None or lineno < 1 or lineno > len(lines):
        return ""
    start = max(0, lineno - 1 - window)
    end = min(len(lines), lineno + window)
    out = []
    for i in range(start, end):
        prefix = "-> " if i == lineno - 1 else "   "
        out.append(f"{i + 1:4d}:{prefix}{lines[i]}")
    return "\n".join(out)


# ==================== JSON 추출(견고) ====================

_JSON_BLOCK_RE = re.compile(r"(\[\s*\{(?:.|\n)*?\}\s*\])", re.MULTILINE)

def extract_last_json_array(text: str):
    """출력 텍스트에서 마지막 JSON 배열만 안전 추출."""
    candidates = _JSON_BLOCK_RE.findall(text or "")
    for raw in reversed(candidates):
        try:
            return json.loads(raw)
        except Exception:
            continue
    fence = re.findall(r"```(?:json)?\s*($begin:math:display$.*?$end:math:display$)\s*```", text or "", flags=re.DOTALL | re.IGNORECASE)
    for raw in reversed(fence):
        try:
            return json.loads(raw)
        except Exception:
            continue
    return []


# ==================== 영어/ASCII 강제 유틸 ====================
_ASCII_PRINTABLE_RE = re.compile(r"[^\x09\x0a\x0d\x20-\x7E]")

def enforce_english_ascii(s: Optional[str]) -> str:
    """
    응답 텍스트에서 비-ASCII 문자를 제거해 영어/ASCII만 남깁니다.
    (따옴표, 괄호, 기호 등 ASCII는 유지)
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _ASCII_PRINTABLE_RE.sub("", s)
    # 공백 정리
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ==================== LLM 헬퍼 ====================

def build_messages(code_context: str, node: Dict[str, Any]) -> List[Dict[str, str]]:
    # ✅ 프롬프트를 전부 영어로 고정 (예시도 영어)
    user_prompt = f"""
Given the Python code context, explain in ONE short English sentence why the candidate node might be buggy.
Return EXACTLY ONE JSON array with a single object. Keys: "line" (int), "reason" (English, <= 16 words).
Example: [{{"line": 15, "reason": "Possible index access on an empty list"}}]

Python code snippet:
{code_context}

Candidate suspicious node:
{json.dumps([node], indent=2, ensure_ascii=False)}
""".strip()
    return [
        {
            "role": "system",
            "content": (
                "You are an expert Python static analyzer. "
                "ALWAYS reply in ENGLISH ONLY. Use ASCII characters only."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]


@torch.no_grad()
def query_llm_batch(
    tokenizer,
    model,
    messages_list: List[List[Dict[str, str]]],
    sampling_params: Dict[str, Any],
    max_new_tokens: int = 192,
    timeout_s: int = 30,
    retry: int = 1,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """메시지 여러 개를 배치로 생성. 타임아웃/재시도 지원."""
    results: List[Dict[str, Any]] = [{} for _ in range(len(messages_list))]

    def _single_pass(msgs_batch, idx_offset):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs_batch]
        model_inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            **sampling_params,
        )
        start = time.time()
        outputs = model.generate(
            input_ids=model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            **gen_kwargs
        )
        if time.time() - start > timeout_s:
            raise TimeoutError(f"LLM generation exceeded {timeout_s}s")

        for bi in range(outputs.size(0)):
            gen_ids = outputs[bi][len(model_inputs.input_ids[bi]):]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            parsed = extract_last_json_array(text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) and \
               "line" in parsed[0] and "reason" in parsed[0]:
                obj = dict(parsed[0])
                # ✅ reason을 영어/ASCII로 강제
                obj["reason"] = enforce_english_ascii(obj.get("reason"))
                results[idx_offset + bi] = obj
            else:
                # ✅ 실패 시 Raw 메시지도 ASCII로 정제
                raw_preview = enforce_english_ascii(text[:300])
                results[idx_offset + bi] = {"line": None, "reason": f"No valid JSON. Raw: {raw_preview}..."}

    bs = max(1, int(batch_size))
    for attempt in range(retry + 1):
        try:
            for i in range(0, len(messages_list), bs):
                _single_pass(messages_list[i:i+bs], i)
            break
        except (torch.cuda.OutOfMemoryError, TimeoutError) as e:
            torch.cuda.empty_cache()
            if attempt >= retry:
                for j in range(len(results)):
                    if not results[j]:
                        results[j] = {"line": None, "reason": f"LLM error: {type(e).__name__}"}
            else:
                bs = max(2, bs // 2)  # 배치 축소 후 재시도
    return results


# ==================== 노드 랭킹(베이스) ====================

def distance_to_buggy_line(node_line: Optional[int], buggy_line: Optional[int]) -> Optional[int]:
    if node_line is None or buggy_line is None:
        return None
    return abs(node_line - buggy_line)


HEURISTIC_BONUS = (
    ("index", -2),
    ("len(", -1),
    (".append", -1),
    (".pop", -1),
    ("range(", -1),
    ("None", -1),
    ("try:", -1),
    ("except", -1),
    (".get(", -1),
)

TYPE_WEIGHT = {
    "Call": 0, "Assign": 1, "If": 1, "Return": 2,
    "For": 2, "While": 2, "Try": 1, "ExceptHandler": 1, "With": 2
}

def rank_nodes(nodes: List[Dict[str, Any]], buggy_line: Optional[int]) -> List[Dict[str, Any]]:
    scored = []
    for n in nodes:
        line = n.get("line")
        dist = distance_to_buggy_line(line, buggy_line)
        weight = TYPE_WEIGHT.get(n.get("type"), 3)
        code = (n.get("code") or "").strip()
        bonus = 0
        for sig, val in HEURISTIC_BONUS:
            if sig in code:
                bonus += val
        score = (dist if dist is not None else 9999) * 10 + weight + bonus
        m = dict(n)
        m["_score"] = score
        m["_dist"] = dist
        m["_bonus"] = bonus
        scored.append(m)
    scored.sort(key=lambda x: x["_score"])
    return scored


# ==================== 리랭커(규칙 기반) ====================

_REASON_KEYWORDS = {
    "indexerror": 3.0,
    "keyerror": 2.2,
    "typeerror": 2.0,
    "valueerror": 1.6,
    "zerodivision": 2.4,
    "none": 1.8,
    "null": 1.2,
    "empty": 1.4,
    "off-by-one": 1.6,
    "boundary": 1.2,
    "out of range": 1.8,
    "missing return": 1.4,
    "uninitialized": 1.4,
}

_CODE_CUES = {
    "range(": 0.6,
    "len(": 0.5,
    "[": 0.5,
    ".get(": 0.4,
    ".append": 0.3,
    ".pop": 0.3,
    "try:": 0.4,
    "except": 0.4,
    "== None": 0.6,
    "is None": 0.8,
    "!= None": 0.4,
}

def _kw_score(text: str, table: Dict[str, float]) -> float:
    t = (text or "").lower()
    s = 0.0
    for k, w in table.items():
        if k in t:
            s += w
    return s

def rerank_by_reason_and_code(
    nodes_topk: List[Dict[str, Any]],
    suspicious_results: List[Dict[str, Any]],
    alpha_reason: float = 8.0,
    beta_code: float = 3.0,
    gamma_dist: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    기존 base score(_score)를 바탕으로
    - reason 키워드(강함)
    - 코드 패턴(약함)
    - (옵션) 거리 패널티
    를 감안해 재점수화 후 정렬.
    반환: suspicious_results의 복사본 + 점수 필드.
    """
    ranked = []
    for n, r in zip(nodes_topk, suspicious_results):
        base = float(n.get("_score", 1e4))
        reason = str(r.get("reason", ""))
        code = str(n.get("code", "") or r.get("code", ""))
        dist = n.get("_dist", None)
        s_reason = _kw_score(reason, _REASON_KEYWORDS)
        s_code = _kw_score(code, _CODE_CUES)
        final = base - alpha_reason * s_reason - beta_code * s_code
        if dist is not None and gamma_dist > 0:
            final += gamma_dist * max(0, dist)
        rr = dict(r)
        rr["reranker_score"] = round(final, 3)
        rr["_base_score"] = base
        rr["_reason_bonus"] = round(s_reason, 3)
        rr["_code_bonus"] = round(s_code, 3)
        ranked.append(rr)
    ranked.sort(key=lambda x: x["reranker_score"])
    return ranked


# ==================== 캐시 ====================

class LLMCache:
    def __init__(self, cache_path: Optional[str] = None, max_items: int = 50000):
        self.cache_path = cache_path
        self.max_items = max_items
        self.mem: Dict[str, Dict[str, Any]] = {}
        if cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    self.mem = json.load(f)
            except Exception:
                self.mem = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self.mem.get(key)

    def put(self, key: str, value: Dict[str, Any]):
        if len(self.mem) >= self.max_items:
            # 간단한 drop (필요하면 LRU로 교체)
            self.mem.pop(next(iter(self.mem)))
        self.mem[key] = value

    def flush(self):
        if self.cache_path:
            ensure_dir(os.path.dirname(self.cache_path))
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.mem, f, ensure_ascii=False)


# ==================== 분석 메인 ====================

def _to_int_or_none(v) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return None


def analyze_one_bug(
    bug_id: str,
    item: Dict[str, Any],
    model=None,
    tokenizer=None,
    sampling_params: Optional[Dict[str, Any]] = None,
    topk: int = 10,
    max_ast_depth: int = 2,
    cache: Optional[LLMCache] = None,
    max_new_tokens: int = 192,
    gen_timeout: int = 30,
    batch_size: int = 8,
    enable_rerank: bool = True,
    rerank_alpha_reason: float = 8.0,
    rerank_beta_code: float = 3.0,
    rerank_gamma_dist: float = 0.0,
) -> Dict[str, Any]:
    """단일 버그 분석(원본 데이터 + LLM reason + 리랭크 결과)."""
    function_info = item.get("function", {}) or {}
    function_before = function_info.get("function_before", "") or ""
    buggy_line_location = _to_int_or_none(item.get("buggy_line_location"))

    if not function_before:
        return {"error": f"bug_id={bug_id} has empty function_before", **item}

    nodes = extract_suspicious_nodes_with_ast(function_before, max_depth=max_ast_depth)
    if nodes and "error" in nodes[0]:
        return {"error": nodes[0]["error"], **item}

    nodes_ranked = rank_nodes(nodes, buggy_line_location)
    nodes_topk = nodes_ranked[:topk]

    # 메시지/캐시
    msg_list: List[List[Dict[str, str]]] = []
    cache_keys: List[str] = []
    suspicious_results: List[Dict[str, Any]] = []

    for node in nodes_topk:
        line = node.get("line")
        code_context = get_code_context(function_before, line, window=3)
        node_payload = {
            "line": line,
            "type": node.get("type"),
            "code": node.get("code"),
            "distance_to_buggy": distance_to_buggy_line(line, buggy_line_location),
            "context": code_context,
            "ast_subtree_json": node.get("ast_subtree_json"),
        }
        key_raw = json.dumps({"prompt": code_context, "node": node}, ensure_ascii=False)
        key = sha1(key_raw)
        cache_keys.append(key)
        cached = cache.get(key) if cache else None
        if cached:
            # ✅ 캐시에서도 ASCII 강제(이전 캐시에 비ASCII가 남아있을 수 있음)
            suspicious_results.append({**node_payload, "reason": enforce_english_ascii(cached.get("reason"))})
        else:
            suspicious_results.append({**node_payload, "reason": "LLM pending"})
            msg_list.append(build_messages(code_context, node))

    # LLM 배치 호출
    if msg_list and model and tokenizer and sampling_params:
        outs = query_llm_batch(
            tokenizer, model, msg_list, sampling_params,
            max_new_tokens=max_new_tokens, timeout_s=gen_timeout, retry=1, batch_size=batch_size
        )
        oi = 0
        for i in range(len(suspicious_results)):
            if suspicious_results[i]["reason"] == "LLM pending":
                res = outs[oi] if oi < len(outs) else {"line": None, "reason": "no_output"}
                suspicious_results[i]["reason"] = enforce_english_ascii(res.get("reason"))
                if cache:
                    cache.put(cache_keys[i], {"reason": suspicious_results[i]["reason"]})
                oi += 1
    elif msg_list:
        # 모델 없음: LLM 스킵
        for i in range(len(suspicious_results)):
            if suspicious_results[i]["reason"] == "LLM pending":
                suspicious_results[i]["reason"] = "LLM not executed"

    # 리랭커
    if enable_rerank:
        suspicious_results_reranked = rerank_by_reason_and_code(
            nodes_topk, suspicious_results,
            alpha_reason=rerank_alpha_reason,
            beta_code=rerank_beta_code,
            gamma_dist=rerank_gamma_dist
        )
    else:
        suspicious_results_reranked = suspicious_results

    result = item.copy()
    result.update({
        "buggy_line_context": get_code_context(function_before, buggy_line_location, window=3),
        "suspicious_nodes_topk": suspicious_results,                    # 원본(베이스 정렬)
        "suspicious_nodes_topk_reranked": suspicious_results_reranked,  # 리랭크 결과
    })
    return result


# ==================== 모델 로더 ====================

def load_model(model_name: str, max_memory_gb: int = 24):
    print(f"모델 로딩중: {model_name}")
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    max_memory_config = {0: f"{max_memory_gb}GiB", "cpu": "90GiB"}
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    kwargs = dict(
        quantization_config=quantization_config,
        device_map="auto",
        max_memory=max_memory_config
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, attn_implementation="flash_attention_2", **kwargs
        )
    except Exception:
        print("Flash Attention 2 미지원: 기본 Attention으로 로드합니다.")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    print("모델 로딩 완료.")
    return tokenizer, model


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="AST+LLM 의심노드 분석기 with Reranker (v3)")
    parser.add_argument("--input_json", default="./Results/1.DataSeterAgentResult.json", help="입력 JSON 경로")
    parser.add_argument("--output_json", default="./Results/2.LLM_Analyzed_Results.json", help="출력 JSON 경로")
    parser.add_argument("--topk", type=int, default=10, help="버그당 상위 K 의심 노드")
    parser.add_argument("--save_every", type=int, default=25, help="N개 처리마다 체크포인트 저장")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    parser.add_argument("--no_model", action="store_true", help="LLM 호출 없이 AST 분석만 수행")
    parser.add_argument("--local_model_path", default="../Agent/qwen1.5-7b-chat", help="로컬 모델 경로")
    parser.add_argument("--batch_size", type=int, default=8, help="LLM 배치 크기")
    parser.add_argument("--gen_timeout", type=int, default=30, help="LLM 타임아웃(sec)")
    parser.add_argument("--max_new_tokens", type=int, default=192, help="생성 토큰 상한")
    parser.add_argument("--cache_path", default="./Results/cache/llm_reason_cache.json", help="LLM 응답 캐시 경로")
    parser.add_argument("--max_ast_depth", type=int, default=2, help="AST 서브트리 JSON 최대 깊이")
    parser.add_argument("--no_rerank", action="store_true", help="리랭커 비활성화")
    parser.add_argument("--rerank_alpha_reason", type=float, default=8.0, help="reason 가중치")
    parser.add_argument("--rerank_beta_code", type=float, default=3.0, help="code 패턴 가중치")
    parser.add_argument("--rerank_gamma_dist", type=float, default=0.0, help="거리 패널티(옵션)")

    args = parser.parse_args()
    set_global_determinism(args.seed)

    ensure_dir(os.path.dirname(args.output_json))
    tmp_path = args.output_json + ".tmp"

    with open(args.input_json, "r", encoding="utf-8") as f:
        bugs_data = json.load(f)

    cache = LLMCache(args.cache_path)
    tokenizer = model = None
    sampling_params = None

    if not args.no_model:
        if not os.path.isdir(args.local_model_path):
            print(f"오류: 모델 경로 '{args.local_model_path}'를 찾을 수 없습니다.")
            return
        tokenizer, model = load_model(args.local_model_path)
        sampling_params = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}

    results: Dict[str, Any] = {}
    all_ids = list(bugs_data.keys())
    total = len(all_ids)

    try:
        for idx, bug_id in enumerate(tqdm(all_ids, desc="Analyzing bugs (v3)"), 1):
            item = bugs_data[bug_id]
            try:
                one = analyze_one_bug(
                    str(bug_id), item,
                    model=model, tokenizer=tokenizer,
                    sampling_params=sampling_params,
                    topk=args.topk,
                    max_ast_depth=args.max_ast_depth,
                    cache=cache,
                    max_new_tokens=args.max_new_tokens,
                    gen_timeout=args.gen_timeout,
                    batch_size=args.batch_size,
                    enable_rerank=not args.no_rerank,
                    rerank_alpha_reason=args.rerank_alpha_reason,
                    rerank_beta_code=args.rerank_beta_code,
                    rerank_gamma_dist=args.rerank_gamma_dist,
                )
            except torch.cuda.OutOfMemoryError as oom:
                one = {"error": f"CUDA OOM: {oom}", **item}
                torch.cuda.empty_cache()
            except Exception as e:
                one = {"error": str(e), **item}
            results[str(bug_id)] = one

            if args.save_every and (idx % args.save_every == 0):
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                cache.flush()
                print(f"\n[체크포인트] {idx}/{total} -> {tmp_path}")

    finally:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        cache.flush()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"\n최종 결과 저장: {args.output_json}")


if __name__ == "__main__":
    main()