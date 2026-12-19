# KSC2025: CodeDiffusion

> **CodeDiffusion: 디퓨전 모델을 활용한 확률적 디버깅 기반 최소 변경 프로그램 정정 기법**
> CodeDiffusion: A Probabilistic Debugging-Based Approach for Minimal-Change Program Repair Using Diffusion Models

이현수, 양근석 (한경국립대학교) · 한국정보과학회 2025 한국소프트웨어종합학술대회(KSC 2025) 논문집 420–422쪽 · [DBpia](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12577666)

LLM이 Python 버그를 고칠 때 코드를 필요 이상으로 바꾸지 않도록, 먼저 "어느 노드에 어떤 편집을 할지"를 디퓨전 방식으로 뽑고 그 편집 계획을 패치 생성의 조건으로 주는 실험 코드입니다. BugsInPy 버그 51개에서 버그마다 후보를 최대 10개 만들고 실제 테스트로 평가했습니다.

## 흐름

| 단계 | 스크립트 | 하는 일 | 결과 파일 |
|---|---|---|---|
| 1 | `1.DataSeterAgent.py` | 버그 메타데이터(`bugs_meta_data.json`)를 실험용 형식으로 정리 | `Results/1.DataSeterAgentResult.json` |
| 2 | `2.LlmASTReasonAnalyzer.py` | 함수의 AST에서 의심 노드를 뽑고 LLM으로 의심 이유를 붙여 순위를 매김 | `Results/2.LLM_Analyzed_Results.json` |
| 3 | `3.Bm25.py` | BM25로 유사 버그를 찾고 E5 임베딩(`intfloat/e5-small-v2`)과 규칙으로 재정렬 | `Results/3.BM25Result.json` |
| 4 | `4.GenerateBugfixPrompt.py` | 의심 노드와 유사 수정 사례를 묶어 프롬프트 생성 | `Results/4.GeneratePromResult.json` |
| 5 | `5.Diffusion.py` | 편집 계획(연산, 노드) 후보를 디퓨전 샘플러로 추출 | `Results/patch/5.PatchesResults_Transformer_Fixed.json` |
| 6 | `6.TokenPatchGeneratorAgent (1).py` | 편집 계획을 조건으로 LLM이 패치 코드 생성 | `Results/patch/6.PatchesResults*.json` |
| 비교 | `base.py` | 편집 계획 없이 원본 코드만으로 패치를 만드는 기준 조건 | `Results/patch/6.PatchesResults_pure_baseline.json` |
| 평가 | `evaluate.py`, `pass_at_k.py` | BugsInPy 프로젝트를 체크아웃해 패치를 넣고 테스트 실행, pass@k 계산 | `bugsinpy/patch/` |

5단계의 편집 연산은 `KEEP`, `Replace`, `InsertBefore`, `InsertAfter`, `Delete`, `GuardAdd` 여섯 가지입니다. 이 저장소에는 별도 학습 단계가 없고, 2단계에서 얻은 의심 노드 순위를 노드 사전 확률로, 변경이 적은 쪽을 선호하는 분포를 연산 사전 확률로 삼아 표본을 뽑습니다. 가이던스 세기와 편집 개수는 `--node_guidance`, `--op_guidance`, `--lambda_edits`, `--max_edits`로 조절합니다.

## 실행

패치 생성 LLM은 Qwen1.5-7B-Chat을 로컬 경로에서 불러옵니다(기본값 `../Agent/qwen1.5-7b-chat`). 2·6단계와 `base.py`는 GPU가 필요합니다.

```bash
python 1.DataSeterAgent.py
python 2.LlmASTReasonAnalyzer.py --local_model_path <모델 경로>   # --no_model 이면 AST 분석만
python 3.Bm25.py
python 4.GenerateBugfixPrompt.py
python 5.Diffusion.py --k 10
python "6.TokenPatchGeneratorAgent (1).py" --model_name <모델 경로> --max_per_bug 10 \
    --out_file Results/patch/6.PatchesResults10.json
python base.py --model_name <모델 경로>                          # 기준 조건
```

평가는 BugsInPy가 설치된 환경에서 실행합니다. `Dockerfile`은 `soarsmu/bugsinpy` 이미지를 바탕으로 합니다.

```bash
python evaluate.py --dataset bugsinpy --model_inference_dirs patch
python pass_at_k.py --dataset bugsinpy --model_inference_dirs patch
```

평가 스크립트는 마지막으로 실행한 상태 그대로여서 읽는 파일 이름이 코드에 고정되어 있습니다. `evaluate.py`는 `6.PatchesResults_pure_baseline.json`을, `pass_at_k.py`는 `unittest_result_6.PatchesResults10.json`을 읽습니다. 다른 결과를 평가하려면 그 줄을 바꿔야 합니다.

의존 패키지 목록 파일은 따로 없습니다. 주요 패키지는 `torch`, `transformers`, `bitsandbytes`, `rank_bm25`, `sentence-transformers`, `numpy`, `scipy`, `tqdm`, `psutil`, `matplotlib`, `astunparse`입니다.

## 들어 있는 결과

| 위치 | 내용 |
|---|---|
| `Results/` | 단계별 중간 결과(버그 51개)와 검색·LLM 캐시 |
| `Results/patch/` | 생성된 편집 계획과 패치 후보 |
| `bugsinpy/patch/unittest_result_*.json`, `pass_k_result_*.txt` | 후보별 테스트 통과 여부 |
| `pass_at_k_metrics.csv`, `pass_at_k_*.png` | pass@k 집계와 그림(`png.py`로 그림) |

## 알아둘 점

- `temp_workspaces/`는 평가 중에 체크아웃된 BugsInPy 프로젝트(pandas) 사본이 그대로 올라간 것으로, 실험 코드가 아닙니다.
- `defects4j_*` 파일은 Java(Defects4J) 평가용 보조 코드입니다. 이 저장소의 결과는 BugsInPy 기준입니다.

## 같은 연구 흐름의 저장소

- [DSA2025_AgentReapir](https://github.com/lhs9275/DSA2025_AgentReapir): AST 분석과 BM25 검색으로 패치를 생성하는 AgentRepair (IEEE DSA 2025)
- [KCSE2026_DiffusionRepair](https://github.com/lhs9275/KCSE2026_DiffusionRepair): 디퓨전 편집 계획 모델을 학습해 쓰는 연구 (KCSE 2026)
- [KCC2026_IterativeRepair](https://github.com/lhs9275/KCC2026_IterativeRepair): 오류 유형 피드백을 쓰는 반복 정정 (KCC 2026)
