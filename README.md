# When Does a Memory Descendant Need Repair?

Official code for **When Does a Memory Descendant Need Repair? Structural Lineage vs. Stale State in Persistent Agent Memory** (ICLR 2027).  
[[Paper (arXiv:2611.35443)](https://arxiv.org/abs/2611.35443)]

![Overview](assets/fig1_three_objects.png)

When an upstream source fact is corrected in a persistent LLM agent, downstream conclusions written earlier can stay active and mislead later answers. This codebase implements our controlled persistent-memory lifecycle, dependency-guided repair operator, provenance baselines (oracle structural, LLM material-support, value-agreement, minimal certificate, but-for, and matched random), and public multi-hop evaluation on MemoryAgentBench.

## Installation

```bash
pip install -r requirements.txt
```

To run experiments with LLMs, copy `.env.example` to `.env` and add your `OPENAI_API_KEY` and/or `DEEPSEEK_API_KEY`. Model configurations are in `configs/second_reader.yaml`.

## Quickstart (No API Calls)

You can run the full closed-loop depth sweep locally with our deterministic symbolic reader (`trusting`) and compute structural/stale coverage and certificate containment:

```bash
python src/run_closed.py --family depth --reader trusting --seeds 0-49 --arms oracle,S0,cutoff,value,cert,rule
python analysis/closed_eval.py --family depth
```

This generates the depth-sweep episodes in `data/` and writes logs to `runs/raw/v05_depth_trusting/`. Both `value` and `cert` reach 100% of stale states with roughly half the re-derivations of `oracle`, whereas `S0` (root-only correction) and `rule` (single-parent but-for) leave probe errors behind.

To run the symbolic lifecycle verification of Proposition 2 (Table 8; takes a few minutes for 20,000 systems per rule family):

```bash
python analysis/theorem_check.py
```

## Running LLM Experiments

### Controlled Testbed

```bash
# Closed-loop depth sweep: D in {1,3,5} (Table 16) and D = 1..5 (Table 20)
python src/run_closed.py --family depth --reader luna_api --seeds 0-49 --depths 1,3,5 --arms oracle,llm,value,cert,rule,matched:0,cutoff,rollback,S4 --tag D135
python src/run_closed.py --family depth --reader deepseek --seeds 0-49 --arms oracle,llm,value,cert --tag all

# Non-unate rules and wide branching graphs (Table 19)
python src/run_closed.py --family nonunate --reader luna_api --seeds 0-49 --arms S0,oracle,value,cert,rule,llm
python src/run_closed.py --family wide --reader deepseek --seeds 0-49 --arms S0,oracle,value,cert,rule,llm

# Retrieval budget, distractor, and retrieval-miss sweeps (Table 17)
python src/run_closed.py --family sens --reader luna_api --seeds 0-24 --k 8 --arms S0,oracle,value,llm --tag K8
python src/run_closed.py --family sens --reader luna_api --seeds 0-24 --k 2 --miss 0.25 --arms S0,oracle,value,llm --tag miss25

# Evaluate and summarize runs into analysis/review/
python analysis/closed_eval.py --family depth
python analysis/closed_summary.py depth
```

Use a distinct `--tag` when running different `--depths`, `--seeds`, or sensitivity flags under the same `(family, reader)` so earlier `.jsonl` logs are not overwritten.

### Public Multi-Hop Benchmark (MemoryAgentBench)

Download the MemoryAgentBench `Conflict_Resolution` parquet and place it at `data/public/MemoryAgentBench/data/Conflict_Resolution-00000-of-00001.parquet`, then run:

```bash
python src/layerb_prov2.py --reader luna_api --split mh_6k --order reversed
python analysis/public_summary.py
```

## Code Organization

```text
src/
  lifecycle.py       # Memory lifecycle simulator and reachability repair operator
  provenance.py      # Provenance graphs (oracle, llm, value, cert, rule, matched, perturbations)
  generator.py       # Base synthetic episode generator (gen_v1)
  depth.py           # Depth-sweep chain construction (D = 1..5)
  gen_stress.py      # Non-unate and wide branching graph families
  reader.py          # Prompt rendering, caching, and reader clients
  compat_reader.py   # Direct OpenAI / DeepSeek API client
  attributor.py      # Material-support attributor wrapper
  run_closed.py      # Main closed-loop runner
  run_depth.py       # Replay-era depth sweep runner
  run_second.py      # Delay and edge-perturbation runners
  layerb*.py         # MemoryAgentBench single-hop, multi-hop, and LLM-attribution runners
analysis/            # Coverage/certificate evaluation, bootstrap CIs, theorem check, and ablations
configs/             # Frozen model and synthetic benchmark settings
prompts/             # Reader prompt templates
```

Raw model logs (`runs/`) and plotting scripts are omitted to keep the repository lightweight.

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

This repository is released under the [MIT License](LICENSE).
