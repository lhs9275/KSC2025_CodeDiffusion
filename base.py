# =============================================
# File: 6.TokenPatchGeneratorAgent_pure_baseline.py
# Desc: Diffusion(편집 가이드) 미사용 "순수 버그 패치" 베이스라인
#       - edits의 후보/힌트 전혀 사용하지 않음
#       - 원본 코드 + (선택) 버그 설명/파일/함수명만 컨텍스트로 사용
# I/O:  edits = ./Results/patch/5.PatchesResults_Transformer_Fixed.json  (code만 사용)
#       prom  = ./Results/4.GeneratePromResult.json (선택: desc/file/function)
#       out   = ./Results/patch/6.PatchesResults_pure_baseline.json
# =============================================
import re
import ast
import json
import textwrap
import random
import copy
import logging
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from argparse import ArgumentParser, Namespace

from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import psutil
import difflib

# --- 로깅 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# ===== 경로 기본값 =====
DEFAULT_EDITS_PATH   = Path("./Results/patch/5.PatchesResults_Transformer_Fixed.json")
DEFAULT_PROMPTS_PATH = Path("./Results/4.GeneratePromResult.json")  # optional
DEFAULT_OUT_PATH     = Path("./Results/patch/6.PatchesResults_pure_baseline.json")

# ===== 정규식 =====
CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)
DEFCLASS_HEAD_RE = re.compile(r"^\s*(def|class)\s", re.MULTILINE)

# ===== 금지 패턴 =====
BANNED_PATTERNS = [
    r"\bimport\s",
    r"\.\.\.",
    r"\braise\s+NotImplementedError\b",
    r"\bprint\s*\(",
]
BANNED_TOKENS = [re.compile(p) for p in BANNED_PATTERNS]

# ====== 공통 유틸 ======
def safe_get(data: Any, path: List[Any], default: Any = None) -> Any:
    cur = data
    for k in path:
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            return default
    return cur

def get_by_path(row: Dict[str, Any], dotpath: str) -> Optional[str]:
    cur = row
    for k in dotpath.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur if isinstance(cur, str) else None

POSSIBLE_CODE_KEYS = [
    "code", "base.code", "original.code", "original_code",
    "function.code", "source", "src", "text"
]

def find_base_code(row: Dict[str, Any], prom_row: Dict[str, Any], code_path: Optional[str]) -> str:
    # 1) 명시 경로 우선
    if code_path:
        v = get_by_path(row, code_path)
        if v and isinstance(v, str) and v.strip():
            return v
    # 2) 흔한 키 후보 자동 탐색
    for k in POSSIBLE_CODE_KEYS:
        v = get_by_path(row, k) if "." in k else row.get(k)
        if isinstance(v, str) and v.strip():
            return v
    # 3) prompts 쪽에 있을 수도 있음(드문 케이스)
    for k in ["code", "original_code", "function.code"]:
        v = get_by_path(prom_row, k) if "." in k else prom_row.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""

def extract_correct_block(text: str) -> str:
    if not text:
        return ""
    # ##correct 이후만 취하기
    m = re.search(r"^[ \t]*##correct[ \t]*$", text, flags=re.IGNORECASE | re.MULTILINE)
    sub = text[m.end():].strip() if m else text.strip()
    # 코드펜스 제거
    m2 = CODE_FENCE_RE.search(sub)
    candidate = (m2.group(1) if m2 else sub).strip()
    # 섹션 헤더 절단
    candidate = re.split(r"^###\s", candidate, flags=re.MULTILINE)[0].strip()
    # 첫 def/class부터 자르기
    m3 = DEFCLASS_HEAD_RE.search(candidate)
    if m3:
        candidate = candidate[m3.start():]
    candidate = candidate.replace("\x00", "").replace("```", "")
    try:
        if candidate:
            candidate = textwrap.dedent(candidate).strip()
    except IndentationError:
        pass
    return candidate

def ast_ok(py_text: str) -> Tuple[bool, Optional[str]]:
    try:
        ast.parse(py_text)
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"

def canon(code: str) -> str:
    s = re.sub(r"#.*", "", code)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def score_candidate(context_row: Dict[str, Any], base_code: str, code: str, ast_pass: bool) -> int:
    try:
        if not code.strip():
            return -1000
        score = 0
        if ast_pass:
            score += 100
        else:
            return -500

        fn_name = (safe_get(context_row, ["function", "function_name"]) or
                   context_row.get("function_name") or "").strip()
        if fn_name and re.search(rf"^\s*(def|class)\s+{re.escape(fn_name)}\b", code, re.M):
            score += 25
        else:
            score -= 35

        if base_code:
            seq_matcher = difflib.SequenceMatcher(None, canon(base_code), canon(code))
            score += int(seq_matcher.ratio() * 30)

        if "pass" in code or "..." in code or "NotImplementedError" in code:
            score -= 50
        for pat in BANNED_TOKENS:
            if pat.search(code):
                score -= 20

        n_lines = len(code.strip().splitlines())
        if n_lines <= 2:
            score -= 30
        elif n_lines > 200:
            score -= 25

        return score
    except Exception:
        return 0

# ===== LLM 클라이언트 =====
class QwenClient:
    def __init__(self, model_name: str):
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16

        use_fa2 = False
        try:
            import flash_attn  # noqa: F401
            use_fa2 = True
        except Exception:
            pass
        attn_impl = "flash_attention_2" if use_fa2 else "sdpa"

        quantization_config = None
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            logging.info(f"Loading model: {model_name} (4-bit + {attn_impl.upper()})")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                quantization_config=quantization_config,
                dtype=dtype,
                attn_implementation=attn_impl,
                device_map="auto",
            )
        except Exception as e:
            logging.warning(f"4-bit load failed ({e}); falling back to FP16 w/ {attn_impl.upper()}.")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                dtype=dtype,
                attn_implementation=attn_impl,
                device_map="auto",
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.model = torch.compile(self.model)
            logging.info("torch.compile enabled.")
        except Exception as e:
            logging.warning(f"torch.compile skipped: {e}")

        self._process = psutil.Process(os.getpid())

    def _gpu_mem_mb(self) -> Optional[float]:
        try:
            if torch.cuda.is_available():
                return float(torch.cuda.memory_allocated() / (1024 * 1024))
        except Exception:
            pass
        return None

    @torch.no_grad()
    def generate(self, prompts: List[str], gen_args: Dict[str, Any]) -> List[Dict[str, Any]]:
        chats = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            try:
                chats.append(self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                ))
            except Exception:
                chats.append(p)

        enc = self.tokenizer(
            chats,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=gen_args.get("max_input_tokens", 4096),
        ).to(self.model.device)

        bsz = enc.input_ids.shape[0]
        do_sample = bool(gen_args.get("do_sample", False))
        temps = [max(0.2, min(1.2, float(gen_args.get("temperature", 0.8)) * (0.9 + 0.2*random.random()))) for _ in range(bsz)] if do_sample else [0.0]*bsz
        top_ps = [max(0.6, min(0.98, float(gen_args.get("top_p", 0.9)) * (0.9 + 0.2*random.random()))) for _ in range(bsz)] if do_sample else [1.0]*bsz

        outputs = []
        start = 0
        while start < bsz:
            end = min(start + gen_args.get("batch_size", 4), bsz)
            cur = {k: v[start:end] for k, v in enc.items()}

            t = float(temps[start])
            p = float(top_ps[start])
            gen_out = self.model.generate(
                **cur,
                do_sample=do_sample,
                temperature=t,
                top_p=p,
                repetition_penalty=float(gen_args.get("repetition_penalty", 1.05)),
                max_new_tokens=int(gen_args.get("max_new_tokens", 480)),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            for i in range(gen_out.size(0)):
                txt = self.tokenizer.decode(gen_out[i], skip_special_tokens=True)
                outputs.append({"text": txt})
            start = end

            # 리소스 로그
            rss = self._process.memory_info().rss / (1024*1024)
            gpu_mb = self._gpu_mem_mb()
            logging.info(f"BATCH[{start}/{bsz}] rss={rss:.1f}MB gpu={gpu_mb or 0:.1f}MB")

        return outputs

# ===== 프롬프트 작성 (edits 미사용) =====
def build_pure_prompt(context_row: Dict[str, Any], base_code: str, prom_row: Dict[str, Any]) -> str:
    file_path = context_row.get("file_path") or safe_get(prom_row, ["file_path"]) or ""
    func_name = context_row.get("function_name") or safe_get(prom_row, ["function", "function_name"]) or ""
    bug_desc  = safe_get(prom_row, ["desc"]) or ""

    guide = (
        "다음 파이썬 함수를 올바르게 고쳐라. 문법 오류 없이 실행 가능해야 한다.\n"
        "- 불필요한 import/print/ellipsis/NotImplementedError 사용 금지\n"
        "- 함수 시그니처와 외부 인터페이스는 유지\n"
        "- 출력은 반드시 'def' 또는 'class'로 시작. 설명/코드블록 금지\n"
        "- 수정 코드를 코드블록 없이 바로 시작 (def … 로 시작)\n"
    )

    ctx = []
    if bug_desc:
        ctx.append(f"[버그설명]\n{bug_desc.strip()}")
    if file_path:
        ctx.append(f"[파일]\n{file_path}")
    if func_name:
        ctx.append(f"[함수]\n{func_name}")

    prompt = f"{guide}\n\n[원본]\n{textwrap.dedent(base_code).strip()}\n\n" + ("\n\n".join(ctx))
    return prompt

# ===== 데이터 로딩 =====
def load_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data
    elif isinstance(data, list):
        return {str(i): v for i, v in enumerate(data)}
    else:
        raise ValueError("Unsupported JSON top-level.")

# ===== 파이프라인 =====
def get_parser():
    p = ArgumentParser(description="6.TokenPatchGeneratorAgent — PURE baseline (no diffusion edits)")
    p.add_argument("--model_name", type=str, default="../Agent/qwen1.5-7b-chat")
    p.add_argument("--edits_file", type=Path, default=DEFAULT_EDITS_PATH, help="5번 산출물(JSON, code만 사용)")
    p.add_argument("--prompts_file", type=Path, default=DEFAULT_PROMPTS_PATH, help="4번 산출물(JSON, 선택)")
    p.add_argument("--out_file", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--max_per_bug", type=int, default=10, help="버그당 생성 후보 수 (기본 10)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=480)
    p.add_argument("--do_sample", action="store_true", default=False, help="샘플링 사용")
    p.add_argument("--greedy", action="store_true", help="그리디 강제 (do_sample 무시)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow_prompt_duplicates", action="store_true", help="동일 프롬프트 중복 허용(샘플링 다중생성용)")
    p.add_argument("--code_path", type=str, default=None, help="edits row에서 코드가 들어있는 dot-path (예: base.code)")
    return p


def main(args: Namespace):
    # 시드 고정(샘플링 활성화 시에도 base seed 통일)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.edits_file.exists():
        logging.error(f"edits_file not found: {args.edits_file}")
        return

    edits_dict = load_json(args.edits_file)
    prom_dict  = load_json(args.prompts_file) if args.prompts_file.exists() else {}

    client = QwenClient(args.model_name)

    # jobs: (bug_id, sample_idx, prompt, context_row, base_code)
    jobs: List[Tuple[str, int, str, Dict[str, Any], str]] = []
    for bug_id, row in edits_dict.items():
        ctx = copy.deepcopy(prom_dict.get(bug_id) or {})

        # 함수명/파일명 보강
        if "function_name" not in row and safe_get(ctx, ["function", "function_name"]):
            row["function_name"] = safe_get(ctx, ["function", "function_name"])
        if "file_path" not in row and ctx.get("file_path"):
            row["file_path"] = ctx.get("file_path")

        # 순수 프롬프트에 넣을 base_code 탐색 (자동/수동 경로 지원)
        base_code = find_base_code(row, ctx, args.code_path) or ""
        if not base_code.strip():
            logging.warning(f"[{bug_id}] base code missing — skip. (try --code_path)")
            continue

        pure_prompt = build_pure_prompt(row, base_code, ctx)

        # 샘플 수 만큼 같은 프롬프트 추가 (샘플링 시 중복 허용 태그로 해시 충돌 회피)
        for s in range(max(1, int(args.max_per_bug))):
            tag = f"\n# attempt={s+1}" if (args.do_sample and not args.greedy) else ""
            prompt = pure_prompt + tag
            jobs.append((bug_id, s, prompt, row, base_code))

    if not jobs:
        logging.warning("no jobs to run.")
        return

    # 배치 실행
    B = max(1, int(args.batch_size))
    results: Dict[str, Any] = {}

    seen_prompt_hash = set()

    for i in tqdm(range(0, len(jobs), B), desc="generate"):
        batch = jobs[i:i+B]

        # 동일 프롬프트 dedupe (옵션)
        if args.allow_prompt_duplicates:
            uniq_batch = batch
        else:
            uniq_batch = []
            for job in batch:
                _, _, ptxt, _, _ = job
                h = hashlib.sha1(ptxt.encode("utf-8")).hexdigest()
                if h not in seen_prompt_hash:
                    uniq_batch.append(job)
                    seen_prompt_hash.add(h)
        if not uniq_batch:
            continue

        prompts = [j[2] for j in uniq_batch]

        gen_args = {
            "batch_size": len(uniq_batch),
            "max_new_tokens": int(args.max_new_tokens),
            "do_sample": (False if args.greedy else bool(args.do_sample)),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "repetition_penalty": float(args.repetition_penalty),
            "max_input_tokens": 4096,
        }
        outs = client.generate(prompts, gen_args)

        # 결과 매핑
        for job, o in zip(uniq_batch, outs):
            bug_id, idx, _, ctx_row, base_code = job
            text = o.get("text") or ""
            code = extract_correct_block(text)
            ok, err = ast_ok(code)
            score = score_candidate(ctx_row, base_code, code, ok)

            if bug_id not in results:
                results[bug_id] = {
                    "code": base_code,
                    "file_path": ctx_row.get("file_path"),
                    "function_name": ctx_row.get("function_name"),
                    "candidates": []
                }
            results[bug_id]["candidates"].append({
                "edit_idx": int(idx),
                "text": text,
                "code": code,
                "ast": {"ok": ok, "err": err},
                "score": score,
            })

    # 후보 정렬 및 상위 N만 저장
    for bug_id in results.keys():
        results[bug_id]["candidates"].sort(key=lambda x: x.get("score", -10**9), reverse=True)
        results[bug_id]["candidates"] = results[bug_id]["candidates"][: max(1, int(args.max_per_bug))]

    # 저장
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info(f"saved: {args.out_file}")


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)