# =============================================
# File: 5.Diffusion.py
# Desc: CodeDiffusion 기반 패치 생성기 (Transformer 적용 및 페이로드 예측 제거)
#       [수정] 해시 충돌 문제를 해결하기 위해 고유 node_id 사용
# I/O:   in = ./Results/4.GeneratePromResult.json
#        priors = ./Results/2.LLM_Analyzed_Results.json
#        out = ./Results/patch/5.PatchesResults_Transformer_Fixed.json
# =============================================
import json, re, argparse, random, math, contextlib
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 경로 ----------
DEFAULT_IN_PATH = Path("./Results/4.GeneratePromResult.json")
DEFAULT_OUT_PATH = Path("./Results/patch/5.PatchesResults_Transformer_Fixed.json")
DEFAULT_PRIORS_JSON = Path("./Results/2.LLM_Analyzed_Results.json")

# ---------- 편집 어휘 ----------
OPS = ["KEEP","Replace","InsertBefore","InsertAfter","Delete","GuardAdd"]
OP2ID = {op:i for i,op in enumerate(OPS)}
ID2OP = {i:op for op,i in OP2ID.items()}

# ---------- 유틸 ----------
def set_seed(seed:int=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))

def write_json(obj: Any, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def safe_get(d: Any, path: List[Any], default=None):
    cur = d
    for k in path:
        try: cur = cur[k]
        except (KeyError, IndexError, TypeError): return default
    return cur

# ---------- 코드 복원(핵심) ----------
FULL_BLOCK_RE = re.compile(r"Full Buggy Code.*?```python\s*(.*?)```", re.S)
LANG_FENCE_RE = re.compile(r"```(?:python|py)?\s*([\s\S]*?)```", re.IGNORECASE)

def extract_code_from_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        return ""
    for rx in (FULL_BLOCK_RE, LANG_FENCE_RE, re.compile(r"```([\s\S]*?)```", re.S)):
        m = rx.search(prompt)
        if m:
            return m.group(1).strip()
    return ""

def get_buggy_code(item: Dict[str,Any]) -> str:
    for cand in (
        item.get("code"),
        item.get("buggy_code"),
        safe_get(item, ["function","function_before"]),
        safe_get(item, ["bm25","top",0,"function","function_before"]),
        extract_code_from_prompt(item.get("prompt","")),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand
    return ""

# ---------- 디퓨전 토크나이저 ----------
class EditTokenizer:
    def __init__(self, max_nodes:int=512):
        self.max_nodes=max_nodes

    @property
    def vocab_size(self):
        return {"op": len(OPS), "node": self.max_nodes}

# ---------- Transformer 기반 모델 아키텍처 ----------
class TransformerUNet(nn.Module):
    def __init__(self, vocab_sizes:Dict[str,int], hidden:int=512, nhead:int=8, num_layers:int=4):
        super().__init__()
        self.emb_op = nn.Embedding(vocab_sizes["op"], hidden)
        self.emb_node = nn.Embedding(vocab_sizes["node"], hidden)
        self.time_emb = nn.Embedding(64, hidden)

        self.input_proj = nn.Linear(hidden * 2, hidden)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=nhead, dim_feedforward=hidden*2,
            activation='gelu', batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.time_proj = nn.Linear(hidden, hidden)
        self.ln = nn.LayerNorm(hidden)

        self.head_op = nn.Linear(hidden, vocab_sizes["op"])
        self.head_node = nn.Linear(hidden, vocab_sizes["node"])

    def forward(self, op_ids, node_ids, t):
        h_op = self.emb_op(op_ids)
        h_node = self.emb_node(node_ids)
        
        h = self.input_proj(torch.cat([h_op, h_node], dim=-1))
        
        time_embedding = self.time_emb(t).unsqueeze(1)
        h = h + self.time_proj(time_embedding)
        h = self.ln(h)

        h = self.transformer_encoder(h)

        return self.head_op(h), self.head_node(h)

# ---------- 샘플러 ----------
class DiffusionSampler:
    def __init__(self, model:TransformerUNet, tokenizer:EditTokenizer, T:int=16, device:str="cpu",
                 node_guidance:float=1.0, op_guidance:float=1.0, lambda_edits:float=1.0, max_edits:int=3):
        self.model = model.to(device)
        self.tok = tokenizer
        self.T = T
        self.device=device
        self.node_guidance = node_guidance
        self.op_guidance = op_guidance
        self.lambda_edits = max(1e-6, float(lambda_edits))
        self.max_edits = max_edits
        
        # 최소 변경 선호 prior
        base = [0.70, 0.10, 0.04, 0.04, 0.01, 0.11]
        self.op_prior = torch.tensor(base, dtype=torch.float32, device=self.device)
        self.model.eval()
        self._min_K, self._max_K = 1, self.max_edits

    def _sample_K(self)->int:
        lam = torch.tensor([self.lambda_edits], dtype=torch.float32, device=self.device)
        k = int(torch.poisson(lam).long().item())
        return max(1, min(self.max_edits, k))

    def _entropy(self, p: torch.Tensor) -> float:
        q = p / (p.sum() + 1e-8)
        return float(-(q * (q.clamp_min(1e-8)).log()).sum().item())

    def _adaptive_K(self, node_prior_t: Optional[torch.Tensor]) -> int:
        if node_prior_t is None:
            return self._sample_K()
        p = torch.exp(node_prior_t)
        H = self._entropy(p)
        Hmax = math.log(self.tok.max_nodes + 1e-8)
        ratio = 1.0 - min(1.0, H / max(1e-6, Hmax))
        K = int(round(self._min_K + ratio * (self._max_K - self._min_K)))
        return max(self._min_K, min(self._max_K, K))

    def sample(self, length:int, cond_prior:Optional[List[float]]=None):
        # 무작위 초기화
        op = torch.randint(low=0, high=len(OPS), size=(1, length), device=self.device)
        node = torch.randint(low=0, high=self.tok.max_nodes, size=(1, length), device=self.device)

        node_prior_t = None
        if cond_prior is not None:
            node_prior_t = torch.tensor(cond_prior, dtype=torch.float32, device=self.device)
            node_prior_t = torch.log(node_prior_t + 1e-8)

        op_prior_log = torch.log(self.op_prior + 1e-8)
        
        use_bf16 = (self.device.startswith("cuda") and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        amp_ctx = torch.cuda.amp.autocast if self.device.startswith("cuda") else contextlib.nullcontext

        with amp_ctx(dtype=dtype):
            for step in range(self.T, 0, -1):
                t = torch.full((1,), step % 64, dtype=torch.long, device=self.device)
                with torch.no_grad():
                    logits_op, logits_node = self.model(op, node, t)
                
                # 단계적 가이던스 스케일
                phase = 1.0 + 0.5 * (1.0 - step / self.T)
                if node_prior_t is not None:
                    logits_node = logits_node + (self.node_guidance * phase) * node_prior_t
                logits_op = logits_op + (self.op_guidance * phase) * op_prior_log

                op = torch.distributions.Categorical(logits=logits_op).sample()
                node = torch.distributions.Categorical(logits=logits_node).sample()

        op = op.squeeze(0)
        node = node.squeeze(0)

        # KEEP 제외 슬롯 후보
        idxs = [i for i in range(length) if int(op[i].item()) != OP2ID["KEEP"]]
        if not idxs:
            op[0] = OP2ID["GuardAdd"]
            idxs = [0]

        K = self._adaptive_K(node_prior_t)

        # 슬롯 스코어링 (node_prior * op_prior)
        if node_prior_t is None:
            node_prior_vals = torch.full((length,), 1.0 / self.tok.max_nodes, device=self.device)
        else:
            node_prior_vals = torch.exp(node_prior_t)

        op_prior_vals = self.op_prior
        slot_scores = []
        for i in idxs:
            s = float(node_prior_vals[int(node[i].item())].item()) * float(op_prior_vals[int(op[i].item())].item())
            slot_scores.append((s, i))

        # 같은 node에 대해 최고 점수 슬롯만 유지 (중복 제거)
        best_by_node = {}
        for s, i in slot_scores:
            n = int(node[i].item())
            if (n not in best_by_node) or (s > best_by_node[n][0]):
                best_by_node[n] = (s, i)

        dedup_sorted = sorted(best_by_node.values(), key=lambda x: x[0], reverse=True)
        keep_idxs = set(i for _, i in dedup_sorted[:K])

        # 초과 슬롯은 KEEP으로 되돌리기
        for i in idxs:
            if i not in keep_idxs:
                op[i] = OP2ID["KEEP"]

        return op.cpu().tolist(), node.cpu().tolist()

# ---------- prior ----------
def normalize(v:List[float]):
    s=sum(v)+1e-8
    return [x/s for x in v]

# [수정됨] 해시 대신 고유 node_id를 사용하는 함수
def build_node_prior_from_reason(analyzed:Dict[str,Any], bug_id:str, max_nodes:int=512)->List[float]:
    """
    [수정] 불안정한 해시(hash) 대신 2번 스크립트에서 부여한 고유 `node_id`를 직접 사용합니다.
    이를 통해 해시 충돌 문제를 원천적으로 해결하고 prior 정보의 정확도를 높입니다.
    """
    item = analyzed.get(bug_id) or {}
    # 'suspicious_nodes_topk_reranked'를 우선적으로 사용하도록 순서 조정
    nodes = (
        item.get("suspicious_nodes_topk_reranked") or
        item.get("suspicious_nodes_topk") or
        item.get("suspicious_nodes") or
        []
    )
    
    # pri 리스트를 max_nodes 크기로 초기화
    pri = [0.0] * max_nodes
    
    if not nodes:
        # 노드 정보가 없으면 기본 prior 반환
        pri[0] = 1.0
        return normalize(pri)

    # 2번 스크립트에서 생성한 node_id를 사용
    for i, nd in enumerate(nodes):
        node_id = nd.get("node_id")
        if node_id is not None and 0 <= node_id < max_nodes:
            # 순위가 높을수록 더 큰 가중치 부여 (선형 감소)
            pri[node_id] += (len(nodes) - i)
        else:
            # 범위 밖이거나 필드 없음 → 무시
            pass

    # 유효한 node_id가 없으면 기본값
    if sum(pri) == 0:
        pri[0] = 1.0
        
    return normalize(pri)

# ---------- 메인 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_file", type=str, default=str(DEFAULT_IN_PATH))
    ap.add_argument("--priors_file", type=str, default=str(DEFAULT_PRIORS_JSON))
    ap.add_argument("--out_file", type=str, default=str(DEFAULT_OUT_PATH))
    ap.add_argument("--timesteps", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--max_nodes", type=int, default=512, help="의심 노드의 최대 개수. Tokenizer의 vocab 크기를 결정합니다.")
    ap.add_argument("--max_edits", type=int, default=3, help="K의 상한")
    ap.add_argument("--seq_len", type=int, default=6, help="시퀀스 슬롯 길이")
    ap.add_argument("--node_guidance", type=float, default=1.5, help="노드 prior 가이던스 계수")
    ap.add_argument("--op_guidance", type=float, default=1.2, help="연산 prior 가이던스 계수")
    ap.add_argument("--lambda_edits", type=float, default=1.0, help="편집 개수 K의 포아송 λ")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=10, help="버그당 생성 후보 수")
    args, _ = ap.parse_known_args()
    
    set_seed(args.seed)

    prom = read_json(Path(args.in_file))
    pri_all = read_json(Path(args.priors_file)) if Path(args.priors_file).exists() else {}

    tok = EditTokenizer(args.max_nodes)
    model = TransformerUNet(tok.vocab_size, hidden=args.hidden)
    
    # torch.compile (PyTorch 2.x 이상)
    if int(torch.__version__.split('.')[0]) >= 2:
        print("Compiling model with torch.compile()...")
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"torch.compile failed: {e}")
        
    sampler = DiffusionSampler(
        model, tok, T=args.timesteps, device=args.device,
        node_guidance=args.node_guidance,
        op_guidance=args.op_guidance,
        lambda_edits=args.lambda_edits,
        max_edits=args.max_edits
    )

    out: Dict[str, Any] = {}

    for bug_id, item in prom.items():
        code = get_buggy_code(item)
        node_prior = build_node_prior_from_reason(pri_all, bug_id, args.max_nodes)

        cands=[]
        for _ in range(args.k):
            op_ids, node_ids = sampler.sample(
                length=args.seq_len,
                cond_prior=node_prior
            )
            edits=[]
            for op_i, n_i in zip(op_ids, node_ids):
                if ID2OP[op_i]=="KEEP":
                    continue
                edits.append({"op": ID2OP[op_i], "node_bin": int(n_i)})

            if not edits:
                edits=[{"op":"GuardAdd","node_bin":0}]
            
            cands.append({
                "analysis":"Transformer-based diffusion model generated an edit plan (op, node). Payload generation required.",
                "edits": edits
            })

        out[bug_id]={
            "meta": {"file": item.get("file_path"), "function": item.get("function_name")},
            "code": code,
            "candidates": cands,
            "gen_meta": {
                "model_type": "TransformerUNet_ID_Fixed",
                "timesteps": args.timesteps,
                "seq_len": args.seq_len,
                "k_candidates": args.k,
                "node_guidance": float(sampler.node_guidance),
                "op_guidance": float(sampler.op_guidance),
                "lambda_edits": float(sampler.lambda_edits),
                "max_edits": int(sampler.max_edits)
            }
        }

    write_json(out, Path(args.out_file))
    print(f"[OK] wrote {args.out_file}")

if __name__=="__main__":
    main()