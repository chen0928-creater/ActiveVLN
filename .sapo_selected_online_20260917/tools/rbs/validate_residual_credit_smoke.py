"""Read-only, CPU-only fail-closed validation of the RCR preflight."""
import argparse
import json
import math
import re
from pathlib import Path

import torch

from verl.trainer.ppo.residual_credit_history import ResidualCreditHistory, restore_credit_checkpoint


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
    history_enabled = bool(state["config"].get("history_cap", {}).get("enable", False))
    history = ResidualCreditHistory(state["config"]) if history_enabled else None
    restore_credit_checkpoint(state, state["config"], args.step, history)
    if state["config"]["mode"] != "residual":
        raise RuntimeError("RCR recovery marker is inconsistent")
    if history_enabled and not any(history.records.values()):
        raise RuntimeError("history-cap preflight collected no identifiable contrasts")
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
            if "edges" in group and group.get("history_used_for_actor_credit", False) != history_enabled:
                raise RuntimeError("RCR evidence/checkpoint history mode mismatch")
            for e in group.get("edges", []):
                if len(e["D"]) != 4 or e["variance_after"] > e["variance_before"] + 1e-8:
                    raise RuntimeError("invalid G4 residual component")
                if history_enabled:
                    h = e["history"]
                    expected_beta = min(max(e["beta_raw"], 0), h["cap"])
                    if (not math.isclose(e["beta_used_before_balance"], expected_beta, abs_tol=1e-10)
                            or (not h["ready"] and h["cap"] != 0)):
                        raise RuntimeError("historical cap/current-beta invariant failed")
    if nonzero == 0 and not history_enabled:
        raise RuntimeError("RCR preflight did not exercise a nonzero local credit; inspect evidence")
    # Optimizer/grad diagnostics are logged by the unchanged actor trainer.
    log = args.run_dir / ("train_step0_to6.log" if args.step == 6 else "train_resume_step6_to12.log")
    text = log.read_text(errors="replace")
    resume_kind = "history-cap" if history_enabled else "stateless"
    if args.step == 12 and f"[Residual Credit] validated {resume_kind} resume at step 6" not in text:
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
                      "history_cap_enabled": history_enabled,
                      "history_records": sum(map(len, history.records.values())) if history else 0,
                      "credit_still_cold": history_enabled and nonzero == 0,
                      "full_checkpoint_files": len(required), "resume_verified": args.step == 12}, sort_keys=True))


if __name__ == "__main__":
    main()
