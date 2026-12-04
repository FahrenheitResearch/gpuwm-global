# SPDX-License-Identifier: Apache-2.0
# Part of gpuwm-global; see LICENSE and NOTICE at the root of the distribution.
"""A worked example of ArWen Global through gpuwm's PyTorch front (experimental, opt-in).

    python -m arwen_global.ad.torch_example --case t42 --json example.json

One number, a uniform offset ``b`` (K) added to every soil-temperature layer at the window start, is
fitted with ``torch.optim.LBFGS`` so that the engine's skin temperature after one step matches
a target.  The target is the same engine run with a known offset of ``--true-offset`` K, so this is a
twin test of the machinery: it shows the gradient through the front is usable for fitting a parameter
of the model's own inputs, not that the model fits observations.  The fit uses the start one engine
step after the cold start; the loss is then also reported, before and after, on a start it never saw:
the same planet ``--heldout-extra`` engine steps later.
"""
from __future__ import annotations

import argparse
import json
import time


def run(case: str = "t42", steps: int = 1, true_offset: float = 0.5, iters: int = 6, heldout_extra: int = 3,
        log=print) -> dict:
    import torch
    from gpuwm.ad.torch import EngineModel
    from gpuwm.ad.torch.registry import get

    t0 = time.time()
    ad = get("arwen-global")
    state, win = ad.build_case(case)
    later = ad.advance(ad.copy_state(state), win, heldout_extra)

    def module(st):
        return EngineModel(ad, st, win, inputs=("sfc_soil_temperature_k",), outputs=("sfc_temperature_k",),
                           steps=steps)

    train_m, held_m = module(state), module(later)

    def target(m):
        x = m.initial()["sfc_soil_temperature_k"]
        with torch.no_grad():
            return m({"sfc_soil_temperature_k": x + true_offset})["sfc_temperature_k"]

    tgt_train, tgt_held = target(train_m), target(held_m)
    x_train = train_m.initial()["sfc_soil_temperature_k"]
    x_held = held_m.initial()["sfc_soil_temperature_k"]

    def loss_of(m, x, tgt, b):
        y = m({"sfc_soil_temperature_k": x + b})["sfc_temperature_k"]
        return ((y - tgt) ** 2).mean()

    b = torch.zeros((), dtype=torch.float64, device=train_m.device, requires_grad=True)
    with torch.no_grad():
        before = {"train": float(loss_of(train_m, x_train, tgt_train, b)),
                  "heldout": float(loss_of(held_m, x_held, tgt_held, b))}
    opt = torch.optim.LBFGS([b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")
    evals = []

    def closure():
        opt.zero_grad()
        loss = loss_of(train_m, x_train, tgt_train, b)
        loss.backward()
        evals.append({"b": float(b.detach()), "loss": float(loss.detach()), "grad": float(b.grad)})
        log(f"  evaluation {len(evals)}: b = {evals[-1]['b']:+.6f} K, loss {evals[-1]['loss']:.6e} K^2")
        return loss

    opt.step(closure)
    with torch.no_grad():
        after = {"train": float(loss_of(train_m, x_train, tgt_train, b)),
                 "heldout": float(loss_of(held_m, x_held, tgt_held, b))}
    out = {"case": case, "grid": f"T{win.cfg.truncation}", "steps": steps, "true_offset_K": true_offset,
           "fitted_offset_K": float(b.detach()), "evaluations": len(evals), "trace": evals,
           "loss_before": before, "loss_after": after,
           "heldout": f"the same planet {heldout_extra} engine steps later than the training start",
           "seconds": time.time() - t0, "compiler": train_m.compiler}
    log(f"fitted offset {out['fitted_offset_K']:+.6f} K (target made with {true_offset:+.3f} K) in "
        f"{len(evals)} evaluations; loss train {before['train']:.4e} -> {after['train']:.4e}, held-out start "
        f"{before['heldout']:.4e} -> {after['heldout']:.4e} K^2 ({out['seconds']:.0f} s)")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m arwen_global.ad.torch_example", description=__doc__.split("\n\n")[0])
    p.add_argument("--case", default="t42", choices=("t42", "t127"))
    p.add_argument("--steps", type=int, default=1, help="window steps; the adjoint's gradient door takes 1")
    p.add_argument("--true-offset", type=float, default=0.5)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--heldout-extra", type=int, default=3)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    r = run(a.case, a.steps, a.true_offset, a.iters, a.heldout_extra)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
