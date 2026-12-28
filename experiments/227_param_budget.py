r"""Exact per-module trainable-parameter counts for the released model, the graph network and the ladder.

Instantiates every model and counts, so the reported numbers cannot drift from the code.

    python experiments/227_param_budget.py
Out: outputs/results/canonical/param_budget.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "results" / "canonical"


def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def by_module(model, wanted):
    out = {}
    for name, mod in model.named_children():
        if name in wanted:
            out[name] = count(mod)
    return out


def main():
    import torch
    from src.models.spectral75k import LADDER, LadderNet, Spectral75k
    from src.models.v5.neuro_chrono_graph_v5 import NeuroChronoGraphV5
    torch.manual_seed(0)
    s75 = Spectral75k(n_classes=2)
    v5 = NeuroChronoGraphV5(n_channels=19, n_classes=2)
    rep = {"spectral75k": {"total": count(s75), "modules": {
        "spectral extractor (parameter-free)": count(s75.spectral),
        "node projection 12->128": count(s75.proj),
        "coordinate montage embedding": count(s75.montage),
        "gated attention pool over electrodes": count(s75.pool),
        "classifier head 128->128->2": count(s75.head)}},
        "graph_0_96M": {"total": count(v5), "modules": {
            "spectral extractor (parameter-free)": count(v5.spectral),
            "node projection 12->128": count(v5.spectral_proj),
            "coordinate montage embedding": count(v5.montage),
            "raw-waveform path": count(v5.raw_nodes) + count(v5.raw_proj),
            "band encoder (ablation only)": count(v5.band_encoder),
            "node LayerNorm": count(v5.node_norm),
            "wPLI band prior (ablation only)": count(v5.prior),
            "adaptive graph learning": count(v5.adaptive_graph),
            "gated graph convolutions (x2)": sum(count(g) for g in v5.gat_layers),
            "graph attention pool": count(v5.graph_pool),
            "lobe-coupling stream": count(v5.modular),
            "temporal stream": count(v5.temporal),
            "fusion LayerNorm": count(v5.embed_norm),
            "classifier head 384->128->2": count(v5.classifier)}},
        "ladder": {}}
    for k, kw in LADDER.items():
        rep["ladder"][k] = count(LadderNet(**kw))
    rep["ladder"]["full graph network (v5)"] = count(v5)

    # every network in the benchmark, for the capacity correlation. The NCG versions carry branches (band
    # encoders, MMSE and uncertainty heads, metadata conditioning) that get no input or loss in this benchmark,
    # so the primary count is the parameters that receive a gradient from the classification loss on an
    # EEG-only batch, exactly as trained; the declared total is kept alongside.
    import importlib.util
    spec = importlib.util.spec_from_file_location("e161", ROOT / "experiments" / "161_deep_per_task.py")
    e161 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e161)

    def trained(model):
        model.train(); model.zero_grad(set_to_none=True)
        x = torch.randn(4, 19, 1024); y = torch.tensor([0, 1, 0, 1])
        torch.nn.functional.cross_entropy(e161.logits(model, x), y).backward()
        return sum(p.numel() for p in model.parameters() if p.grad is not None)

    nets = {"spectral75k": s75, "ncg_v5": NeuroChronoGraphV5(n_channels=19, n_classes=2)}
    for name in ("shallow", "deep4", "eegnet", "conformer", "atcnet", "eegnex", "eegitnet", "ncg_v2", "ncg_v3"):
        try:
            nets[name] = e161.make_binary(name, "cpu")
        except Exception as e:                                           # noqa: BLE001
            print(f"  [skip] {name}: {type(e).__name__} {e}")
    for k, kw in LADDER.items():
        if k != "spectral":
            nets[f"ladder_{k}"] = LadderNet(**kw)
    allp = {k: trained(m) for k, m in nets.items()}
    rep["all_models"] = allp
    rep["all_models_declared_total"] = {k: count(m) for k, m in nets.items()}
    print("parameter counts:", json.dumps(allp, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "param_budget.json").write_text(json.dumps(rep, indent=1))

    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
