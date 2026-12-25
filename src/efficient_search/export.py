"""ONNX export of the trained student, FP32 parity checks and dynamic INT8 quantization."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np

from efficient_search import metrics
from efficient_search.ioutil import ARTIFACTS, atomic_write_json, load_config, sha256_file
from efficient_search.pilot import Context, build_spans
from efficient_search.train import CKPT_DIR, run_name
from efficient_search.workflow import M1_DIR, load_tokenizers, split_lists

INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]
QUANTIZED_OP_TYPES = ["MatMul", "Gemm"]


def onnx_dir(variant: str, seed: int) -> Path:
    return ARTIFACTS / "onnx" / run_name(variant, seed)


def make_session(path: Path, intra: int = 4, inter: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra
    opts.inter_op_num_threads = inter
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def ort_score(session, tok, max_length: int, pairs, batch_size: int) -> list[float]:
    """Raw logits from ONNX Runtime; pairs are padded to the longest in each batch."""
    out: list[float] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        enc = tok([q for q, _ in chunk], [d for _, d in chunk], padding=True, truncation=False,
                  return_tensors="np")
        if enc["input_ids"].shape[1] > max_length:
            raise ValueError("student input exceeds the token ceiling")
        feeds = {n: enc[n].astype(np.int64) for n in INPUT_NAMES}
        out.extend(session.run(["logits"], feeds)[0][:, 0].astype(np.float64).tolist())
    return out


def export_logits_graph(model, path: Path) -> str:
    """Export a sequence-classification model to one logits-only ONNX file with dynamic axes."""
    import onnx
    import torch

    out_dir = path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    class LogitsOnly(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.inner(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).logits

    wrapper = LogitsOnly(model).eval()
    example = tuple(torch.ones((2, 16), dtype=torch.long) for _ in INPUT_NAMES)
    example[2].zero_()
    tmp = out_dir / (path.stem + ".tmp.onnx")
    exporter = "torch.onnx.export(dynamo=True)"
    try:
        batch, seq = torch.export.Dim("batch"), torch.export.Dim("sequence")
        program = torch.onnx.export(
            wrapper, example, input_names=INPUT_NAMES, output_names=["logits"],
            dynamic_shapes=tuple({0: batch, 1: seq} for _ in INPUT_NAMES), dynamo=True,
        )
        program.save(str(tmp))
    except Exception as error:  # documented fallback to the TorchScript exporter
        exporter = f"torch.onnx.export(dynamo=False) after dynamo failure: {type(error).__name__}"
        torch.onnx.export(
            wrapper, example, str(tmp), input_names=INPUT_NAMES, output_names=["logits"],
            dynamic_axes={n: {0: "batch", 1: "sequence"} for n in INPUT_NAMES + ["logits"]},
            dynamo=False,
        )
    proto = onnx.load(str(tmp))
    onnx.save(proto, str(path), save_as_external_data=False)  # one self-contained file
    tmp.unlink(missing_ok=True)
    for stray in out_dir.glob(path.stem + ".tmp.onnx*"):
        stray.unlink()
    return exporter


def export(variant: str, seed: int) -> int:
    import onnx
    import torch
    from transformers import AutoModelForSequenceClassification

    ckpt = CKPT_DIR / run_name(variant, seed)
    out_dir = onnx_dir(variant, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model_fp32.onnx"
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32).eval()

    exporter = export_logits_graph(model, path)
    onnx.checker.check_model(str(path))
    proto = onnx.load(str(path))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                 "special_tokens_map.json"):
        if (ckpt / name).exists():
            (out_dir / name).write_bytes((ckpt / name).read_bytes())

    # Parity on every development pair, with batches of 6 so the last batch is partial.
    ctx = Context()
    scfg = ctx.cfg["student"]
    ttok, stok = load_tokenizers(ctx)
    dev_lists = split_lists(ctx, "dev")
    spans = build_spans(ctx, dev_lists, ttok, stok)
    flat = [(q, d) for q, docs in dev_lists for d in docs]
    pairs = [(ctx.ds.queries[q], spans[(q, d)]["text"]) for q, d in flat]
    from efficient_search import student as S

    torch.set_num_threads(4)
    torch_scores = np.array(S.score_pairs(model, stok, scfg, pairs, "cpu", batch_size=6))
    ort_scores = np.array(ort_score(make_session(path), stok, scfg["max_length"], pairs, 6))
    atol = rtol = 1e-4
    by_query_t = collections.defaultdict(list)
    by_query_o = collections.defaultdict(list)
    for (q, _), a, b in zip(flat, torch_scores, ort_scores):
        by_query_t[q].append(a)
        by_query_o[q].append(b)
    changed, overlap = 0, []
    for q, docs in dev_lists:
        rt = metrics.rank_documents(docs, by_query_t[q])
        ro = metrics.rank_documents(docs, by_query_o[q])
        changed += rt != ro
        overlap.append(len(set(rt[:10]) & set(ro[:10])) / 10)
    report = {
        "checkpoint": str(ckpt.relative_to(ARTIFACTS.parent)),
        "exporter": exporter,
        "opset": {o.domain or "ai.onnx": o.version for o in proto.opset_import},
        "ir_version": proto.ir_version,
        "inputs": [
            {"name": i.name, "shape": [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]}
            for i in proto.graph.input
        ],
        "outputs": [o.name for o in proto.graph.output],
        "checker": "passed",
        "pairs_compared": len(pairs),
        "batch_size": 6,
        "final_batch_size": len(pairs) % 6 or 6,
        "sequence_length_range": [
            min(v["student_tokens"] for v in spans.values()),
            max(v["student_tokens"] for v in spans.values()),
        ],
        "atol": atol,
        "rtol": rtol,
        "allclose": bool(np.allclose(ort_scores, torch_scores, atol=atol, rtol=rtol)),
        "max_abs_logit_error": float(np.max(np.abs(ort_scores - torch_scores))),
        "queries_with_any_ranking_change": changed,
        "mean_top10_overlap": float(np.mean(overlap)),
        "file_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    atomic_write_json(M1_DIR / "export_parity.json", report)
    print(report)
    return 0 if report["allclose"] else 1


def quantize(variant: str, seed: int) -> int:
    import onnx
    import onnxruntime
    from onnx import TensorProto
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = onnx_dir(variant, seed)
    src, dst = out_dir / "model_fp32.onnx", out_dir / "model_int8.onnx"
    settings: dict[str, Any] = {
        "method": "onnxruntime.quantization.quantize_dynamic",
        "weight_type": "QInt8",
        "per_channel": False,
        "reduce_range": False,
        "op_types_to_quantize": QUANTIZED_OP_TYPES,
        "activations": "quantized at run time per tensor (DynamicQuantizeLinear, uint8)",
        "preprocessing": "none",
    }
    tmp = out_dir / "model_int8.tmp.onnx"
    quantize_dynamic(
        str(src), str(tmp), weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
        op_types_to_quantize=QUANTIZED_OP_TYPES,
    )
    tmp.replace(dst)
    onnx.checker.check_model(str(dst))
    before, after = onnx.load(str(src)), onnx.load(str(dst))

    def op_counts(proto):
        return dict(sorted(collections.Counter(n.op_type for n in proto.graph.node).items()))

    def weights(proto):
        return {i.name: i for i in proto.graph.initializer}

    int_types = {TensorProto.INT8: "int8", TensorProto.UINT8: "uint8"}
    w_after = weights(after)
    integer = {
        n: {"dtype": int_types[i.data_type], "shape": list(i.dims)}
        for n, i in w_after.items()
        if i.data_type in int_types and len(i.dims) >= 2
    }
    init_names = set(weights(before))
    unconverted = [
        {"name": n.name, "op": n.op_type,
         "has_constant_weight": any(i in init_names for i in n.input)}
        for n in after.graph.node
        if n.op_type in QUANTIZED_OP_TYPES
    ]
    float_bytes = sum(
        int(np.prod(i.dims)) * 4 for i in w_after.values()
        if i.data_type == TensorProto.FLOAT and len(i.dims) >= 2
    )
    session = make_session(dst)
    feeds = {n: np.ones((3, 9), dtype=np.int64) for n in INPUT_NAMES}
    feeds["token_type_ids"][:] = 0
    logits = session.run(["logits"], feeds)[0]
    report = {
        "source": str(src.relative_to(ARTIFACTS.parent)),
        "settings": settings,
        "onnxruntime": onnxruntime.__version__,
        "op_counts_fp32": op_counts(before),
        "op_counts_int8": op_counts(after),
        "integer_weight_tensors": integer,
        "integer_weight_count": len(integer),
        "integer_weight_elements": int(sum(np.prod(v["shape"]) for v in integer.values())),
        "remaining_float_matrix_bytes": float_bytes,
        "remaining_ops_of_quantized_types": unconverted,
        "cpu_inference_ok": bool(np.isfinite(logits).all() and logits.shape == (3, 1)),
        "providers": session.get_providers(),
        "file_bytes_fp32": src.stat().st_size,
        "file_bytes_int8": dst.stat().st_size,
        "sha256_int8": sha256_file(dst),
    }
    atomic_write_json(M1_DIR / "quantization.json", report)
    print({k: v for k, v in report.items() if k != "integer_weight_tensors"})
    return 0 if integer and report["cpu_inference_ok"] else 1


def source_seed() -> int:
    return load_config()["training"]["source_seed"]
