"""Read-only, CPU-only fail-closed validation of the RCR preflight."""
import argparse
import json
import math
import re
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir / "checkpoints"
    checkpoint = root / f"global_step_{args.step}"
    required = ["data.pt", "length_frontier.pt", "residual_credit_stats.pt",
                "method_state/amr_rank0.pt", "method_state/amr_rank1.pt", "actor/huggingface/config.json"]
    for rank in (0, 1):
        required += [f"actor/{kind}_world_size_2_rank_{rank}.pt" for kind in ("model", "optim", "extra_state")]
    for name in required:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"missing full recovery artifact: {path}")
    state = torch.load(checkpoint / "residual_credit_stats.pt", map_location="cpu", weights_only=False)
    if (state["schema_version"] != "activevln.residual_credit.v1" or state["step"] != args.step
            or state["diagnostic_only"] is not True or state["config"]["mode"] != "residual"):
        raise RuntimeError("RCR recovery marker is inconsistent")
    rows = [json.loads(line) for line in (root / "residual_credit_evidence.jsonl").read_text().splitlines() if line.strip()]
    if [r["step"] for r in rows] != list(range(1, args.step+1)):
        raise RuntimeError("missing/duplicate RCR updates across checkpoint restore")
    nonzero = 0
    for row in rows:
        m = row["metrics"]
        if m["residual_credit/max_decomposition_error"] > 1e-6 or m["residual_credit/prefix_loss_tokens"] != 0:
            raise RuntimeError("RCR mathematical/mask invariants failed")
        if m["residual_credit/groups"] != 8:
            raise RuntimeError("RCR changed the 8xG4 batch")
        nonzero += m["residual_credit/nonzero_edges"]
        for group in row["groups"]:
            if group.get("history_used_for_actor_credit", False):
                raise RuntimeError("historical actor credit contamination")
            for e in group.get("edges", []):
                if len(e["D"]) != 4 or e["variance_after"] > e["variance_before"] + 1e-8:
                    raise RuntimeError("invalid G4 residual component")
    if nonzero == 0:
        raise RuntimeError("RCR preflight did not exercise a nonzero local credit; inspect evidence")
    # Optimizer/grad diagnostics are logged by the unchanged actor trainer.
    log = args.run_dir / ("train_step0_to6.log" if args.step == 6 else "train_resume_step6_to12.log")
    text = log.read_text(errors="replace")
    if args.step == 12 and "[Residual Credit] validated stateless resume at step 6" not in text:
        raise RuntimeError("resume was not actually exercised")
    if "actor/grad_norm" not in text or "actor/pg_loss" not in text:
        raise RuntimeError("missing actor update diagnostics")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    values = re.findall(r"actor/(grad_norm|pg_loss):\s*([-+\w.]+)", clean)
    if not values or not all(math.isfinite(float(v)) for _, v in values):
        raise RuntimeError("nonfinite or unparseable actor loss/gradient diagnostics")
    if not any(k == "grad_norm" and float(v) > 0 for k, v in values):
        raise RuntimeError("actor gradients were never nonzero")
    print(json.dumps({"validated_step": args.step, "nonzero_edges": nonzero,
                      "full_checkpoint_files": len(required), "resume_verified": args.step == 12}, sort_keys=True))


if __name__ == "__main__":
    main()
