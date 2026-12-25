"""Low-rank factorization of the student's feed-forward projections.

For a linear weight W of shape [out, in], ``torch.svd_lowrank`` gives
W ~= U diag(S) V^T.  A rank-r replacement is two linear layers with no
activation in between:

    down: in -> r,   weight = V[:, :r]^T            (no bias)
    up:   r -> out,  weight = U[:, :r] * S[:r]       (carries the original bias)

Stored weights drop from out*in to r*(out + in).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from efficient_search.ioutil import ARTIFACTS, atomic_write_json, sha256_file

LOWRANK_DIR = ARTIFACTS / "lowrank"


def target_paths(model: nn.Module, pattern: str) -> list[str]:
    """Full module paths of the linear layers to factor, in sorted order."""
    regex = re.compile(pattern)
    return sorted(n for n, m in model.named_modules() if regex.match(n) and isinstance(m, nn.Linear))


def get_module(model: nn.Module, path: str) -> nn.Module:
    module = model
    for part in path.split("."):
        module = getattr(module, part)
    return module


def set_module(model: nn.Module, path: str, new: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    setattr(get_module(model, parent_path) if parent_path else model, name, new)


def decompose(weight: torch.Tensor, q: int, niter: int, seed: int) -> dict[str, Any]:
    """Randomized SVD on CPU in FP32, no centering, singular values sorted descending."""
    w = weight.detach().to("cpu", torch.float32)
    torch.manual_seed(seed)
    start = time.perf_counter()
    with torch.no_grad():
        u, s, v = torch.svd_lowrank(w, q=q, niter=niter, M=None)
        order = torch.argsort(s, descending=True)
        u, s, v = u[:, order], s[order], v[:, order]
    return {"U": u, "S": s, "V": v, "seconds": time.perf_counter() - start,
            "fro2": float((w.double() ** 2).sum())}


def allocate_uniform(n_matrices: int, total_rank: int) -> list[int]:
    if total_rank % n_matrices:
        raise ValueError("total rank is not divisible by the number of matrices")
    return [total_rank // n_matrices] * n_matrices


def allocate_adaptive(
    spectra: list[torch.Tensor], fro2: list[float], paths: list[str], total_rank: int,
    min_rank: int, max_rank: int, step: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Greedy, label-free allocation by spectral energy.

    Every matrix starts at ``min_rank``.  Each increment of ``step`` goes to the
    matrix whose next block of singular values recovers the largest fraction of
    that matrix's own squared Frobenius norm; ties break by module path.
    """
    ranks = [min_rank] * len(paths)
    increments, remainder = divmod(total_rank - sum(ranks), step)
    if remainder or increments < 0:
        raise ValueError("budget is not reachable with this step")
    trace = []
    for number in range(increments):
        gains = {}
        for i, path in enumerate(paths):
            r = ranks[i]
            if r + step <= max_rank and r + step <= len(spectra[i]):
                gains[path] = float((spectra[i][r : r + step].double() ** 2).sum()) / fro2[i]
        if not gains:
            raise ValueError("no matrix can accept another increment")
        chosen = min(gains, key=lambda p: (-gains[p], p))
        ranks[paths.index(chosen)] += step
        trace.append({"increment": number + 1, "chosen": chosen, "gain": gains[chosen],
                      "gains": gains, "ranks_after": list(ranks)})
    check_ranks(ranks, total_rank, min_rank, max_rank, step)
    return ranks, trace


def check_ranks(ranks: list[int], total_rank: int, min_rank: int, max_rank: int, step: int) -> None:
    assert sum(ranks) == total_rank, "total rank differs from the budget"
    assert all(min_rank <= r <= max_rank for r in ranks), "rank outside bounds"
    assert all(r % step == 0 for r in ranks), "rank not divisible by the step"


def factor_parameter_count(shapes: list[tuple[int, int]], ranks: list[int]) -> int:
    return sum(r * (out + inp) for (out, inp), r in zip(shapes, ranks))


def make_factorized(original: nn.Linear, dec: dict[str, Any], rank: int) -> nn.Sequential:
    """Two linear layers equal to the rank-``rank`` truncation of ``original``."""
    weight = original.weight
    down = nn.Linear(original.in_features, rank, bias=False, device=weight.device, dtype=weight.dtype)
    up = nn.Linear(rank, original.out_features, bias=original.bias is not None,
                   device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        down.weight.copy_(dec["V"][:, :rank].T)
        up.weight.copy_(dec["U"][:, :rank] * dec["S"][:rank].unsqueeze(0))
        if original.bias is not None:
            up.bias.copy_(original.bias)
    return nn.Sequential(down, up)


def empty_factorized(in_features: int, out_features: int, rank: int, bias: bool) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, rank, bias=False), nn.Linear(rank, out_features, bias=bias))


def truncated_weight(dec: dict[str, Any], rank: int) -> torch.Tensor:
    """Dense reconstruction, for diagnostics only; never used for inference."""
    return (dec["U"][:, :rank] * dec["S"][:rank]) @ dec["V"][:, :rank].T


def relative_error(weight: torch.Tensor, approx: torch.Tensor) -> float:
    w = weight.detach().double()
    return float(torch.linalg.norm(w - approx.double()) / torch.linalg.norm(w))


def apply_ranks(model: nn.Module, paths: list[str], decs: list[dict], ranks: list[int]) -> nn.Module:
    for path, dec, rank in zip(paths, decs, ranks):
        set_module(model, path, make_factorized(get_module(model, path), dec, rank))
    return model


def save_variant(model: nn.Module, out_dir: Path, manifest: dict[str, Any], config_source: Path) -> None:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "model.safetensors.tmp"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(out_dir / "model.safetensors")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                 "special_tokens_map.json"):
        if (config_source / name).exists():
            (out_dir / name).write_bytes((config_source / name).read_bytes())
    manifest = dict(manifest, weights_sha256=sha256_file(out_dir / "model.safetensors"))
    atomic_write_json(out_dir / "rank_manifest.json", manifest)


def load_variant(variant_dir: Path) -> nn.Module:
    """Rebuild the factorized module structure first, then require a strict state-dict load."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification

    manifest = json.loads((variant_dir / "rank_manifest.json").read_text())
    model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(variant_dir))
    for entry in manifest["matrices"]:
        out_features, in_features = entry["shape"]
        set_module(model, entry["path"],
                   empty_factorized(in_features, out_features, entry["rank"], entry["bias"]))
    model.load_state_dict(load_file(str(variant_dir / "model.safetensors")), strict=True)
    return model.to(torch.float32).eval()


def structure_report(model: nn.Module, paths: list[str]) -> dict[str, Any]:
    """Evidence that the original dense layers are gone from the live model."""
    state = model.state_dict()
    return {
        "targets_are_two_layer_sequences": all(
            isinstance(get_module(model, p), nn.Sequential)
            and len(get_module(model, p)) == 2
            and all(isinstance(m, nn.Linear) for m in get_module(model, p))
            for p in paths
        ),
        "dense_weight_keys_present": [p for p in paths if f"{p}.weight" in state],
        "factor_shapes": {p: [list(get_module(model, p)[0].weight.shape),
                              list(get_module(model, p)[1].weight.shape)] for p in paths},
        "first_factor_has_bias": [get_module(model, p)[0].bias is not None for p in paths],
        "total_parameters": sum(t.numel() for t in model.parameters()),
    }
