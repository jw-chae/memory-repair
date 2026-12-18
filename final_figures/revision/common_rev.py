"""Shared settings for the revision figures. Categorical colours come from a palette checked with the dataviz validator
(light surface: CVD worst adjacent dE 9.1, normal-vision floor 19.6); identity is always doubled by marker shape or direct label."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, plt  # noqa: E402

OUT = ROOT / "final_figures" / "revision"
OUT.mkdir(parents=True, exist_ok=True)
ARM_COLOR = {"oracle": "#2a78d6", "matched-0": "#eb6834", "llm": "#1baf7a", "value": "#eda100", "rule": "#e87ba4", "cert": "#008300", "cutoff": "#6250d6", "S0": "#7F7F7F", "S4": "#BBBBBB",
             "rollback": "#A08C6A", "llm_luna": "#0E6E4C"}
ARM_LABEL = {"oracle": "Oracle structural", "matched-0": "Matched random", "llm": "LLM material-support", "value": "Value-agreement", "rule": "Rule-based but-for", "cert": "Minimal certificate",
             "cutoff": "Oracle + early cutoff", "S0": "No repair", "S4": "Withdraw only", "rollback": "Support check (adapted)", "llm_luna": "LLM (second attributor)"}
ARM_MARK = {"oracle": "D", "matched-0": "X", "llm": "^", "value": "o", "rule": "v", "cert": "P", "cutoff": "*", "S0": "s", "S4": "h", "rollback": "<", "llm_luna": ">"}


def save_rev(fig, name, table=None):
    for ext in ["pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if table is not None:
        table.to_csv(OUT / f"{name}.csv", index=False)
