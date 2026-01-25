# =============================================
# File: evaluate.py  (6번 결과만 테스트)
# =============================================
import json
import os
import subprocess
import textwrap
import logging
import traceback
import multiprocessing
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

from dataset_adapter import BugsInPy, Defects4J, DatasetAdapter

# -------------------- 경로/로그 기본 --------------------
BASE_DIR = Path(__file__).resolve().parent          # 이 파일이 있는 폴더 (예: ~/Diffusion)
RESULTS_DIR = BASE_DIR / "Results"                  # ~/Diffusion/Results

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("evaluation_parallel.log", mode='w', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logging.info(f"[DEBUG] BASE_DIR={BASE_DIR}")
    logging.info(f"[DEBUG] RESULTS_DIR={RESULTS_DIR}")

def get_parser():
    p = ArgumentParser()
    p.add_argument('--dataset', default="bugsinpy", type=str, help="bugsinpy | defects4j")
    p.add_argument('--model_inference_dirs', default="patch", type=str,
                   help="Results 하위 디렉토리(콤마) — 보통 'patch'")
    p.add_argument('--bug_id_list', type=str, default='', help="평가할 bug_id 콤마 리스트 (예: 61,66)")
    p.add_argument('--candidate_limit', type=int, default=20, help="버그당 테스트할 후보 코드 최대 개수")
    return p

def adapter_factory(dataset_name):
    if dataset_name == "bugsinpy":
        return BugsInPy()
    elif dataset_name == "defects4j":
        return Defects4J()
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

# -------------------- 유틸 --------------------
def adjust_indent(code, new_indent):
    dedent_code = textwrap.dedent(code or "")
    return textwrap.indent(dedent_code, ' ' * int(new_indent))

def handle_defects4j_special_cases(bug_meta_data, default_start, default_end):
    project = bug_meta_data.get("project_name")
    defects4j_bug_id = str(bug_meta_data.get("defects4j_id"))
    if project == "jfreechart":
        special = {
            "1": (1790, 1822), "9": (918, 956), "12": (143, 158),
            "13": (422, 489), "24": (123, 129),
        }
        return special.get(defects4j_bug_id, (default_start, default_end))
    return default_start, default_end

def sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in name)

# -------------------- 테스트 실행 --------------------
def execution_tests(adapter: DatasetAdapter, project_path: Path, bug_meta_data, inference_code) -> str:
    try:
        target_file_path = project_path / bug_meta_data['file']['file_path']
        backup_path = Path(str(target_file_path) + ".backup")

        if not target_file_path.exists():
            logging.error(f"Target file not found: {target_file_path}")
            return "Error: file not found"

        subprocess.run(['cp', str(target_file_path), str(backup_path)], check=True)

        function_start = bug_meta_data['function']['function_after_start_line']
        function_end = bug_meta_data['function']['function_after_end_line']

        if adapter.dataset_name == "defects4j":
            function_start, function_end = handle_defects4j_special_cases(
                bug_meta_data, function_start, function_end
            )

        old_lines = target_file_path.read_text(encoding='utf-8').splitlines(keepends=True)

        start_line = old_lines[function_start - 1] if 0 < function_start <= len(old_lines) else ""
        start_indent = len(start_line) - len(start_line.lstrip(" "))
        patched = adjust_indent(inference_code, start_indent)

        new_lines = old_lines[:function_start - 1] + [patched, '\n'] + old_lines[function_end:]
        target_file_path.write_text(''.join(new_lines), encoding='utf-8')

        test_flag = adapter.test(str(project_path))
        return 'Pass' if test_flag == 'Plausible' else 'Fail'

    except Exception as e:
        logging.error(f"Exception during execution_tests for {project_path.name}: {e}", exc_info=True)
        return 'Error: test execution'
    finally:
        # 항상 원복
        try:
            if backup_path.exists():
                subprocess.run(['mv', str(backup_path), str(target_file_path)], check=False)
        except Exception:
            pass

# -------------------- 워커 --------------------
def evaluate_bug_worker(args_tuple):
    """
    입력: (bug_id, bug_meta_data, adapter, evaluate_dir_to_file_dict, candidate_limit)
    """
    bug_id, bug_meta_data, adapter, evaluate_dir_to_file_dict, candidate_limit = args_tuple
    process_id = os.getpid()
    workspace = BASE_DIR / 'temp_workspaces' / f'workspace_{bug_id}_{process_id}'

    try:
        workspace.mkdir(parents=True, exist_ok=True)
        logging.info(f"Processing bug: {bug_id} in workspace: {workspace}")

        bug_key = 'bugsinpy_id' if adapter.dataset_name == 'bugsinpy' else 'defects4j_id'
        project_name = adapter.map_project_name(bug_meta_data['project_name'])

        # checkout to unique workspace
        rel_proj = Path(adapter.build_project_path(project_name, str(bug_meta_data[bug_key]))).name
        checkout_path = workspace / rel_proj

        # 1) checkout
        if not adapter.checkout(project_name, str(bug_meta_data[bug_key]), str(checkout_path)):
            return bug_id, {'status': 'Error: checkout', 'details': {}}

        # 2) compile
        compile_path = (checkout_path / project_name) if adapter.dataset_name == 'bugsinpy' else checkout_path
        if not adapter.compile(str(compile_path)):
            return bug_id, {'status': 'Error: compile', 'details': {}}

        # 3) ground truth
        test_ground_flag = adapter.test(str(compile_path))
        if test_ground_flag != 'Plausible':
            return bug_id, {'status': f'Error: ground_truth_test ({test_ground_flag})', 'details': {}}

        # 4) 6번 산출물 평가
        bug_results = {}
        for model_dir, path_file_dict in evaluate_dir_to_file_dict.items():
            for path, infer_json in path_file_dict.items():
                # 결과 JSON의 bug_id 키는 문자열일 수 있으므로 str()로 접근
                if str(bug_id) not in infer_json:
                    continue

                v = infer_json[str(bug_id)]

                # --- 스키마 호환: guided_outputs / best_choice / candidates 모두 지원 ---
                codes = []

                # 1) 기존 포맷(guided_outputs / best_choice)
                if "guided_outputs" in v:
                    guided = v.get("guided_outputs") or []
                    codes.extend([g.get("code") for g in guided if g.get("code")])

                best_code = (v.get("best_choice") or {}).get("code") if v.get("best_choice") else None
                if best_code and best_code not in codes:
                    codes.insert(0, best_code)

                # 2) 순수 베이스라인 포맷(candidates)
                if "candidates" in v:
                    cand_codes = [c.get("code") for c in (v.get("candidates") or []) if c.get("code")]
                    for c in cand_codes:
                        if c not in codes:
                            codes.append(c)

                if candidate_limit and candidate_limit > 0:
                    codes = codes[:candidate_limit]

                result = {'nucleus_sampling': codes, 'nucleus_sampling_flags': []}
                for code in result['nucleus_sampling']:
                    if not code:
                        result['nucleus_sampling_flags'].append('Error: empty')
                        continue
                    flag = execution_tests(adapter, compile_path, bug_meta_data, code)
                    result['nucleus_sampling_flags'].append(flag)

                bug_results[str(path)] = result

        return bug_id, {'status': 'Success', 'details': bug_results}

    except Exception as e:
        logging.error(f"Unhandled exception for bug {bug_id}: {e}")
        return bug_id, {'status': 'Error: Exception', 'details': {'error': str(e), 'traceback': traceback.format_exc()}}
    finally:
        # 작업공간 정리
        try:
            if workspace.exists():
                subprocess.run(['rm', '-rf', str(workspace)], check=False)
        except Exception:
            pass

# -------------------- 메인 --------------------
def main():
    setup_logging()
    args = get_parser().parse_args()
    adapter = adapter_factory(args.dataset)
    bug_filter = set(args.bug_id_list.split(',')) if args.bug_id_list else None

    # 6번 결과 파일만 적재
    evaluate_dir_to_file_dict = {}
    for model_dir in args.model_inference_dirs.split(','):
        model_dir = model_dir.strip()
        if not model_dir:
            continue
        evaluate_dir_to_file_dict[model_dir] = {}
        path = RESULTS_DIR / model_dir / "6.PatchesResults_pure_baseline.json"
        if path.exists():
            logging.info(f"Loaded inference file: {path}")
            # 디버그: 키 개수와 예시 키 확인
            try:
                _tmp = json.loads(path.read_text(encoding='utf-8'))
                logging.info(f"[DEBUG] {path.name} keys={len(_tmp)} (example key: {next(iter(_tmp)) if _tmp else 'N/A'})")
            except Exception:
                pass
            evaluate_dir_to_file_dict[model_dir][path] = json.loads(path.read_text(encoding='utf-8'))
        else:
            logging.warning(f"Could not find inference file: {path}")

    # 메타데이터 파일 로드 (우선 bugs_meta_data.json → 없으면 all_bugs_meta_data.json)
    meta_path = BASE_DIR / "bugs_meta_data.json"
    if not meta_path.exists():
        alt = BASE_DIR / "all_bugs_meta_data.json"
        if alt.exists():
            meta_path = alt
    if not meta_path.exists():
        raise FileNotFoundError(f"bugs metadata json not found at {meta_path}")

    bugs_meta_data: dict = json.loads(meta_path.read_text(encoding='utf-8'))

    # 작업 큐
    tasks = []
    for bug_id, meta in bugs_meta_data.items():
        if bug_filter and bug_id not in bug_filter:
            continue
        if adapter.should_skip_bug(bug_id):
            logging.info(f"Adapter policy: Skipping bug {bug_id}")
            continue
        tasks.append((bug_id, meta, adapter, evaluate_dir_to_file_dict, int(args.candidate_limit)))

    num_processes = max(1, multiprocessing.cpu_count() - 1)
    logging.info(f"Starting parallel evaluation with {num_processes} processes for {len(tasks)} bugs.")

    all_results = {}
    failed_bugs = {}

    with multiprocessing.Pool(processes=num_processes) as pool:
        for bug_id, result_data in pool.map(evaluate_bug_worker, tasks):
            if result_data['status'] == 'Success':
                all_results[bug_id] = result_data['details']
            else:
                failed_bugs[bug_id] = result_data

    logging.info("All parallel evaluations finished. Aggregating and writing results...")

    # 결과 쓰기
    for model_dir, path_file_dict in evaluate_dir_to_file_dict.items():
        out_dir = BASE_DIR / adapter.dataset_name / sanitize_name(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        for path in path_file_dict.keys():
            name_suf = path.stem  # e.g., 6.PatchesResults_pure_baseline
            eval_json = out_dir / f"unittest_result_{name_suf}.json"
            passk_txt = out_dir / f"pass_k_result_{name_suf}.txt"

            final_json_output = {}
            pass_k_logs = []

            for bug_id, bug_results in all_results.items():
                if str(path) in bug_results:
                    final_json_output[bug_id] = bug_results[str(path)]

                    bug_meta_data = bugs_meta_data[bug_id]
                    bug_key = 'bugsinpy_id' if adapter.dataset_name == 'bugsinpy' else 'defects4j_id'
                    project_name = adapter.map_project_name(bug_meta_data['project_name'])

                    log_msg = f"bug id {bug_id} ({project_name}-{bug_meta_data[bug_key]}) unittest result: {bug_results[str(path)]['nucleus_sampling_flags']}"
                    pass_k_logs.append(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {log_msg}\n")

            eval_json.write_text(json.dumps(final_json_output, indent=2), encoding='utf-8')
            passk_txt.write_text("=========================================\n" + "".join(pass_k_logs), encoding='utf-8')

    if failed_bugs:
        logging.error("Some bugs failed:\n" + json.dumps(failed_bugs, indent=2, ensure_ascii=False))
    logging.info("ALL unittests finished!")

if __name__ == '__main__':
    try:
        multiprocessing.set_start_method('fork')
    except RuntimeError:
        pass
    main()