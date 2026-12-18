# memory-repair

Code for *When Does a Memory Descendant Need Repair? Structural Lineage vs. Stale State in Persistent Agent Memory*
(ICLR 2027; [arXiv:2611.35443](https://arxiv.org/abs/2611.35443)).

![Overview of structural lineage, update sensitivity, and stale stored state](assets/fig1_three_objects.png)

This repository contains the complete code for the study: the memory lifecycle simulator, repair operator,
provenance conditions, episode and stress-family generators, experiment runners (`src/`, `configs/`, `prompts/`),
evaluation/simulation/ablation scripts (`analysis/`), and the five main-paper figure scripts (`final_figures/`).
Logged model runs (`runs/`) and the external MemoryAgentBench parquet are not redistributed here.

## Quick checks (no model calls)

### 1. Closed-loop lifecycle + coverage/certificate evaluation (~15 seconds)

```bash
pip install -r requirements.txt
python src/run_closed.py --family depth --reader trusting --seeds 0-49 --arms oracle,S0,cutoff,value,cert,rule
python analysis/closed_eval.py --family depth
```

`trusting` is a deterministic symbolic reader. `run_closed.py` generates the depth-sweep episodes into `data/` and
writes every reader call and repair event to `runs/raw/v05_depth_trusting/<arm>.jsonl`, and `analysis/closed_eval.py`
computes structural/update-sensitive/stale-state coverage, residual stale fraction, certificate containment, and
re-derivations per episode. Expected output from `run_closed.py`:

```
v05_depth_trusting oracle: cells=250 mean_probe_err=0.000
v05_depth_trusting S0: cells=250 mean_probe_err=2.188
v05_depth_trusting cutoff: cells=250 mean_probe_err=0.000
v05_depth_trusting value: cells=250 mean_probe_err=0.000
v05_depth_trusting cert: cells=250 mean_probe_err=0.000
v05_depth_trusting rule: cells=250 mean_probe_err=0.360
```

What the arms do:

- `oracle`: closure repair over correct structural provenance. It leaves no stale stored state.
- `S0`: root-only correction (no descendant repair).
- `cutoff`: early-cutoff propagation on oracle structural provenance.
- `value`, `cert`, `rule`: value-agreement, minimal-certificate, and rule-based but-for provenance.

Additional arms and provenance specs include `llm`, `matched:<seed>`, `rollback` (adapted support check), `S4`
(withdraw-only), `drop:<p>`, `dropspur:<pm>:<ps>`, `implicit:<p>`, and `ctx:<w>`. See the docstrings of
`src/run_closed.py` and `src/provenance.py`.

### 2. Proposition 2 machine verification (Table 8, no model calls, ~5 minutes)

```bash
python analysis/theorem_check.py
```

Exhaustively checks the monotone value-agreement lemma over all 168 monotone Boolean functions on $n \le 4$ inputs,
enumerates non-unate counterexamples, and runs 20,000-system random-DAG lifecycle simulations across unate, non-unate,
arbitrary truth-table, and 3-valued numeric rule families (`analysis/review/theorem_check.json`).

## Repository layout

| Path | Contents |
|---|---|
| `src/lifecycle.py`, `src/provenance.py`, `src/attributor.py` | Lifecycle simulator, repair operator (`_audit`, `_graph_repair`, `_do_rederive`), provenance conditions (`observed_parents`), and LLM attributor wrapper. |
| `src/generator.py`, `src/depth.py`, `src/gen_stress.py` | Programmatic base, depth-sweep ($D=1$–$5$), non-unate, and wide-graph episode generators (`gen_v1`). |
| `src/reader.py`, `src/compat_reader.py`, `prompts/`, `configs/` | Prompt rendering, response cache, direct OpenAI/DeepSeek API clients, and frozen model settings. |
| `src/run_closed.py`, `src/run_depth.py`, `src/run_second.py`, `src/run.py` | Controlled-testbed experiment runners (closed-loop, depth sweep, delay sweep, edge perturbations). |
| `src/layerb*.py` | Public multi-hop and single-hop MemoryAgentBench runners (`layerb_prov2.py` for LLM attribution). |
| `analysis/*.py` | Closed-loop/replay evaluators, bootstrap summarizers, `theorem_check.py` (Table 8), `phaseA_ablation.py` (§5.1), `prior_methods.py` (`MEMOREPAIR` min-cut, App. F), `cost_and_graph_stats.py` (App. E/H), `stronger_models.py` (App. I), and `public_summary.py` (App. D). |
| `final_figures/` | Plotting scripts for the five main-paper figures: `main/fig1_three_objects.py` (Fig. 1), `main/fig2_provenance_comparison.py` (Fig. 2), `revision/fig_closed_loop.py` (Fig. 3), `main/fig3_public_validity.py` (Fig. 4), and `revision/fig_public_llm.py` (Fig. 5). |

## Running with language models (API costs apply)

API keys are read from environment variables (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`) or from a `.env` file; see
`.env.example`. Direct-API model settings are fixed in `configs/second_reader.yaml`.

```bash
# Closed-loop depth sweep: D in {1,3,5} (Table 16) vs. all depths D=1..5 (Table 20, default)
python src/run_closed.py --family depth --reader luna_api --seeds 0-49 --depths 1,3,5 --arms oracle,llm,value,cert,rule,matched:0,cutoff,rollback,S4 --tag D135
python src/run_closed.py --family depth --reader deepseek --seeds 0-49 --arms oracle,llm,value,cert --tag all

# Non-unate and wide branching stress families (Table 19)
python src/run_closed.py --family nonunate --reader luna_api --seeds 0-49 --arms S0,oracle,value,cert,rule,llm
python src/run_closed.py --family wide --reader deepseek --seeds 0-49 --arms S0,oracle,value,cert,rule,llm

# Retrieval budget, distractor, and retrieval-miss sensitivity (Table 17)
python src/run_closed.py --family sens --reader luna_api --seeds 0-24 --k 8 --arms S0,oracle,value,llm --tag K8
python src/run_closed.py --family sens --reader luna_api --seeds 0-24 --k 2 --miss 0.25 --arms S0,oracle,value,llm --tag miss25

# Evaluate and summarize closed-loop runs (writes CSVs to analysis/review/)
python analysis/closed_eval.py --family depth
python analysis/closed_summary.py depth

# Public multi-hop LLM attribution (Table 11; requires MemoryAgentBench parquet below)
python src/layerb_prov2.py --reader luna_api --split mh_6k --order reversed
python analysis/public_summary.py
```

Notes:

- **Output paths and `--tag`:** `src/run_closed.py` writes logs to `runs/raw/v05_<family>_<reader>[_<tag>]/<arm>.jsonl`.
  Pass a distinct `--tag` whenever running different `--depths`, `--seeds`, `--k`, `--nd`, or `--miss` settings
  within the same `(family, reader)` pair to avoid overwriting earlier logs.
- **Public benchmark data:** The public-benchmark scripts (`src/layerb*.py`) require the MemoryAgentBench
  `Conflict_Resolution` parquet, which is not redistributed here. Place it at
  `data/public/MemoryAgentBench/data/Conflict_Resolution-00000-of-00001.parquet`.
- **Main figure scripts:** Scripts under `final_figures/` read the CSV outputs produced by `analysis/` and `runs/parsed/`
  (the published paper PDFs applied minor legend-label wording polish on top of `fig3_public_validity.py` and
  `fig_public_llm.py` without changing plotted values).
- **Legacy utilities:** `configs/models.yaml` (Codex CLI client) and `prompts/{read_aware_v1,visible_neutral_v1}.txt`
  are retained for completeness and are not used by any reported direct-API result.

## Citation

```bibtex
@inproceedings{chae2027memoryrepair,
  title={When Does a Memory Descendant Need Repair? Structural Lineage vs. Stale State in Persistent Agent Memory},
  author={Chae, Joongwon and Luo, Lihui and Li, Wenjie and Liu, Yang and Liang, Zichen and Lobie, Peter E. and Qin, Peiwu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2611.35443},
  archivePrefix={arXiv},
  primaryClass={cs.AI}
}
```

## License

MIT License — see `LICENSE`.
