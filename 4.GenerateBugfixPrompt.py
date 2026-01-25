# 4.GenerateBugfixPrompt.py — Evidence-guided Prompt Builder (BM25 + Dense aware)
import json
import sys
import copy
import argparse
import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# --- 기본값 (CLI로 덮어쓰기 가능) ---
BASE_DIR = Path("./Results")
DEFAULT_INPUT_JSON_PATH = BASE_DIR / "3.BM25Result.json"
DEFAULT_OUTPUT_JSON_PATH = BASE_DIR / "4.GeneratePromResult.json"

DEFAULT_MAX_SIMILAR_EXAMPLES = 2
DEFAULT_MAX_CODE_LINES = 200
DEFAULT_MAX_LIST_LINES = 30
DEFAULT_MAX_FULL_CODE_LINES = 1000
DEFAULT_MAX_DIFF_LINES = 120
DEFAULT_MAX_TOKEN_LIST = 40  # expanded_tokens 표시 최대 개수

TASK_GUARDRAILS = (
    "### Task & Guardrails\n"
    "- Produce the smallest valid fix; keep APIs/types and intended behavior intact.\n"
    "- Prefer a tight guard or small change near the marked line; avoid broad refactors.\n"
    "- Do not add imports/dependencies unless required; preserve formatting, docstrings, and comments.\n"
    "- No placeholders (`pass`, `...`), no new warnings, and keep the function/class signature unchanged.\n"
)

OUTPUT_PROTOCOL = (
    "### Output Protocol\n"
    "Block 1 - Analysis & Plan: bullet the suspected root cause, the minimal patch idea, and a quick sanity checklist (no code).\n"
    "Block 2 - Final Code: after the literal marker `##correct`, output only the fixed function/class. "
    "Wrap it in a ```python``` fence, keep the original signature, and include surrounding class if needed.\n"
)


# -------------------- IO --------------------
def read_json_file(file_path: Path) -> Optional[Union[Dict[str, Any], List[Any]]]:
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"❌ 오류: 파일을 찾을 수 없습니다 '{file_path}'")
    except json.JSONDecodeError:
        print(f"❌ 오류: JSON 파싱에 실패했습니다 '{file_path}'")
    return None


def write_json_file(data: Union[Dict[str, Any], List[Any]], file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# -------------------- Utils --------------------
def trim_text_by_lines(text: Optional[str], max_lines: int) -> str:
    if not text:
        return ""
    lines = text.replace("\r\n", "\n").splitlines()
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + "\n... (truncated)"
    return "\n".join(lines)


def safe_get(data: Any, path: List[Any], default: Any = None) -> Any:
    cur = data
    for key in path:
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError):
            return default
    return cur


def _as_str(x: Any, fallback: str = "") -> str:
    return x if isinstance(x, str) else fallback


def _lines(txt: Optional[str]) -> List[str]:
    return (txt or "").replace("\r\n", "\n").splitlines()


# -------------------- Evidence helpers --------------------
def get_buggy_function_code(bug_data: Dict[str, Any]) -> str:
    """
    우선순위:
      1) self function.function_before
      2) bm25.top[0].function.function_before (폴백)
    """
    for code in (
        safe_get(bug_data, ["function", "function_before"]),
        safe_get(bug_data, ["bm25", "top", 0, "function", "function_before"]),
    ):
        if isinstance(code, str) and code.strip():
            return code
    return ""


def _score_of_item(item: Dict[str, Any]) -> float:
    # 3.Bm25.py 최신 스키마 호환
    for k in ("score_reranked", "score_bm25_norm", "score"):
        v = item.get(k)
        try:
            return float(v)
        except Exception:
            continue
    return 0.0


def _unified_diff(a: str, b: str, n: int = 3, max_lines: int = DEFAULT_MAX_DIFF_LINES) -> str:
    diff = list(difflib.unified_diff(
        _lines(a), _lines(b), fromfile="before", tofile="after", lineterm="", n=n
    ))
    text = "\n".join(diff)
    return trim_text_by_lines(text, max_lines)


def get_similar_fix_examples(bug_data: Dict[str, Any], count: int) -> List[Dict[str, str]]:
    """
    BM25/Dense 결과에서 function_before/after가 모두 있는 상위 예시를 점수 순으로 반환.
    """
    if count <= 0:
        return []
    top = safe_get(bug_data, ["bm25", "top"], []) or []
    # 점수 내림차순 정렬
    try:
        top = sorted(top, key=_score_of_item, reverse=True)
    except Exception:
        pass

    out: List[Dict[str, str]] = []
    seen_keys = set()
    for item in top:
        func = item.get("function", {}) or {}
        before_code = func.get("function_before")
        after_code = func.get("function_after")
        if not (isinstance(before_code, str) and isinstance(after_code, str)):
            continue
        if not (before_code.strip() and after_code.strip()):
            continue

        # 중복 방지 키: (project, file_path, function_name)
        key = (
            str(item.get("project_name", "")),
            str(item.get("file_path", "")),
            str(func.get("function_name", "")),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)

        out.append({
            "project_name": str(item.get("project_name", "unknown")),
            "file_path": str(item.get("file_path", "")),
            "function_name": str(func.get("function_name", "")),
            "before_code": before_code,
            "after_code": after_code,
            "score": f"{_score_of_item(item):.4f}",
        })
        if len(out) >= count:
            break
    return out


def summarize_commit_info(bug_data: Dict[str, Any], max_code_lines: int) -> str:
    commit_message = (_as_str(safe_get(bug_data, ["commit", "commit_message"]), "") or "").strip()
    commit_diff = trim_text_by_lines(safe_get(bug_data, ["commit", "commit_file_diff"], ""), max_code_lines)
    parts: List[str] = []
    if commit_message:
        parts.append(f"- Message: {commit_message}")
    if commit_diff:
        parts.append(f"- Diff:\n```diff\n{commit_diff}\n```")
    return "\n".join(parts)


def summarize_suspicious_nodes(bug_data: Dict[str, Any], max_list_lines: int) -> str:
    nodes = safe_get(bug_data, ["suspicious_nodes_topk"], []) or []
    if not nodes:
        return ""
    parts = []
    for i, node in enumerate(nodes[:5], 1):
        line = node.get("line", "N/A")
        node_type = node.get("type", "N/A")
        code_snippet = trim_text_by_lines(_as_str(node.get("code"), ""), 5).strip()
        reason = _as_str(node.get("reason"), "")
        parts.append(
            f"{i}. **Line {line}** (type: `{node_type}`)\n"
            f"   - Code:\n```python\n{code_snippet}\n```\n"
            f"   - Reason: {reason}"
        )
    return trim_text_by_lines("\n".join(parts), max_list_lines)


def _mark_buggy_line(full_code: str, buggy_line_content: str) -> str:
    """
    보다 안전하게 버그 라인을 표시:
    1) 완전 일치(공백 제외) 우선
    2) 실패 시 부분 포함 첫 라인에 표시
    """
    if not (full_code and buggy_line_content):
        return full_code

    lines = full_code.split("\n")
    target = buggy_line_content.strip()

    for i, line in enumerate(lines):
        if line.strip() == target:
            lines[i] = f"{line}  # <--- BUGGY LINE"
            return "\n".join(lines)

    for i, line in enumerate(lines):
        if target and target in line:
            lines[i] = f"{line}  # <--- BUGGY LINE"
            return "\n".join(lines)

    return full_code


def _summarize_retrieval_meta(bug_data: Dict[str, Any], max_token_list: int = DEFAULT_MAX_TOKEN_LIST) -> str:
    """
    BM25/Dense 파라미터, 확장 토큰 등을 LLM이 참고할 수 있을 정도로만 축약해서 제공.
    """
    params = safe_get(bug_data, ["bm25", "params"], {}) or {}
    tokens = safe_get(bug_data, ["bm25", "expanded_tokens"], []) or []
    tokens_disp = ", ".join([str(t) for t in tokens[:max_token_list]])
    more = "" if len(tokens) <= max_token_list else f" ...(+{len(tokens) - max_token_list} more)"
    dense = params.get("dense", {}) or {}

    lines = []
    if tokens_disp:
        lines.append(f"- Expanded tokens: {tokens_disp}{more}")
    k1 = params.get("k1"); b = params.get("b")
    if k1 is not None and b is not None:
        lines.append(f"- BM25: k1={k1}, b={b}")
    if dense.get("enabled"):
        lines.append(f"- Dense re-rank: model='{dense.get('model','?')}', weight={dense.get('weight','?')}")
    if not lines:
        return ""
    return "\n".join(lines)


def create_context_string(
    bug_data: Dict[str, Any],
    max_similar: int,
    max_code_lines: int,
    max_list_lines: int,
) -> str:
    pieces: List[str] = []

    # Static analysis 먼저
    susp = summarize_suspicious_nodes(bug_data, max_list_lines)
    if susp:
        pieces.append("### Context 1: Static Analysis Hints\n" + susp)

    # Similar Fix Examples
    examples = get_similar_fix_examples(bug_data, max_similar)
    if examples:
        blocks = []
        for idx, ex in enumerate(examples, 1):
            diff = _unified_diff(ex["before_code"], ex["after_code"], n=3, max_lines=DEFAULT_MAX_DIFF_LINES)
            blocks.append(
                f"#### Example {idx}  (score={ex['score']})\n"
                f"- Project: `{ex['project_name']}`\n"
                f"- File: `{ex['file_path']}`\n"
                f"- Function: `{ex['function_name']}`\n\n"
                f"**Unified Diff (trimmed):**\n```diff\n{diff}\n```\n"
                f"**Buggy Version (trimmed):**\n```python\n{trim_text_by_lines(ex['before_code'], max_code_lines)}\n```\n"
                f"**Fixed Version (trimmed):**\n```python\n{trim_text_by_lines(ex['after_code'], max_code_lines)}\n```"
            )
        pieces.append("### Context 2: Similar Fix Examples\n" + "\n\n".join(blocks))

    # Commit info (있으면)
    commit_summary = summarize_commit_info(bug_data, max_code_lines)
    if commit_summary:
        pieces.append("### Context 3: Related Commit Info\n" + commit_summary)

    # Retrieval 메타 (토큰/파라미터 축약)
    meta = _summarize_retrieval_meta(bug_data, DEFAULT_MAX_TOKEN_LIST)
    if meta:
        pieces.append("### Context 4: Retrieval Meta\n" + meta)

    if not pieces:
        return "No additional context is available."
    return "\n\n---\n\n".join(pieces)


# -------------------- Prompt --------------------
def create_prompt(
    bug_id: str,
    bug_data: Dict[str, Any],
    max_similar: int,
    max_code_lines: int,
    max_list_lines: int,
    max_full_code_lines: int,
) -> str:
    project_name = str(bug_data.get("project_name", "N/A"))
    file_path = str(bug_data.get("file_path", "N/A"))
    function_name = str(safe_get(bug_data, ["function", "function_name"], "N/A"))
    buggy_line_content = (_as_str(bug_data.get("buggy_line_content"), "") or "").strip()
    description = str(bug_data.get("description", "No description provided."))
    full_buggy_code = get_buggy_function_code(bug_data)
    context_string = create_context_string(bug_data, max_similar, max_code_lines, max_list_lines)
    task_and_protocol = f"{TASK_GUARDRAILS}{OUTPUT_PROTOCOL}"

    if full_buggy_code and buggy_line_content:
        full_buggy_code = _mark_buggy_line(full_buggy_code, buggy_line_content)

    return (
        "### Bug INFO\n\n"
        f"**Project:** `{project_name}`\n"
        f"**File:** `{file_path}`\n"
        f"**Function to Fix:** `{function_name}`\n"
        f"**Identified Buggy Line:** `{buggy_line_content}`\n\n"
        "**Bug Description (brief):**\n"
        f"{trim_text_by_lines(description, 60)}\n\n"
        "**Full Buggy Code** (the problematic line is marked with `# <--- BUGGY LINE`):\n"
        "```python\n"
        f"{trim_text_by_lines(full_buggy_code, max_full_code_lines)}\n"
        "```\n\n"
        f"{task_and_protocol}"
        "### Reference Context\n"
        "Use the context below only to confirm the hypothesis and to borrow minimal patch patterns.\n"
        "Avoid large refactors; prefer a one-line or small-guard fix when valid.\n\n"
        f"{context_string}\n\n"
        "Follow the Output Protocol above and produce exactly TWO blocks.\n"
        "##correct\n"
    )


def normalize_top_level(json_obj: Union[Dict[str, Any], List[Any]]) -> Dict[str, Any]:
    if isinstance(json_obj, dict):
        return json_obj
    if isinstance(json_obj, list):
        return {str(i): v for i, v in enumerate(json_obj)}
    raise TypeError("Top-level JSON must be an object or an array.")


def process_file(
    input_path: Path,
    output_path: Path,
    max_similar: int,
    max_code_lines: int,
    max_list_lines: int,
    max_full_code_lines: int,
) -> int:
    source = read_json_file(input_path)
    if source is None:
        return 1

    try:
        processed: Dict[str, Any] = copy.deepcopy(normalize_top_level(source))
    except Exception as e:
        print(f"❌ 입력 JSON 최상위 스키마 변환 실패: {type(e).__name__}: {e}")
        return 1

    errors: Dict[str, str] = {}

    for bug_id, bug_data in processed.items():
        try:
            if not isinstance(bug_data, dict):
                raise TypeError(f"bug '{bug_id}' is not an object")
            processed[bug_id]["prompt"] = create_prompt(
                bug_id,
                bug_data,
                max_similar=max_similar,
                max_code_lines=max_code_lines,
                max_list_lines=max_list_lines,
                max_full_code_lines=max_full_code_lines,
            )
        except Exception as e:
            errors[bug_id] = f"{type(e).__name__}: {e}"
            processed[bug_id]["prompt_error"] = errors[bug_id]

    write_json_file(processed, output_path)

    if errors:
        print(f"⚠️ 일부 항목 생성 실패({len(errors)}건). 'prompt_error' 필드 참조.")
    print(f"✅ 프롬프트가 추가된 JSON 파일 저장 완료: {output_path}")
    return 0 if not errors else 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate LLM prompts for bug-fix tasks (evidence-guided).")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT_JSON_PATH), help="입력 JSON 경로")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT_JSON_PATH), help="출력 JSON 경로")
    p.add_argument("--max-similar", type=int, default=DEFAULT_MAX_SIMILAR_EXAMPLES, help="유사 사례 최대 개수")
    p.add_argument("--max-code-lines", type=int, default=DEFAULT_MAX_CODE_LINES, help="코드 스니펫 최대 줄수")
    p.add_argument("--max-list-lines", type=int, default=DEFAULT_MAX_LIST_LINES, help="리스트 요약 최대 줄수")
    p.add_argument("--max-full-code-lines", type=int, default=DEFAULT_MAX_FULL_CODE_LINES, help="전체 함수 코드 최대 줄수")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rc = process_file(
        input_path=Path(args.input),
        output_path=Path(args.output),
        max_similar=args.max_similar,
        max_code_lines=args.max_code_lines,
        max_list_lines=args.max_list_lines,
        max_full_code_lines=args.max_full_code_lines,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
