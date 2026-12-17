"""Fixed-budget offline fitting on procedurally generated latent pairs."""

import argparse
import json
import math
import time

import torch
from auto_net import FAMILY, Repair, apply
from inputs import ROOT, digest


def data(src, split, device):
    assert (src / "complete.json").is_file()
    rows = [
        json.loads(line) for line in (src / "manifest.jsonl").read_text().splitlines()
    ]
    assert [r["idx"] for r in rows] == list(range(32))
    shards = []
    for r in rows:
        idx = r["idx"]
        expected = "fit" if idx < 24 else ("val" if idx < 28 else "audit")
        assert r["split"] == expected and r["seed"] == 613000 + idx
        assert (
            r["who"]
            == (("call03", "call04") if idx < 28 else ("call07", "call02"))[idx % 2]
        )
        if expected != split:
            continue
        p = src / f"pairs-{idx:02}.pt"
        assert digest(p) == r["sha"]
        d = torch.load(p, map_location="cpu", weights_only=True)
        assert d["v"].shape == (r["n"], 5, 128, 4, 12, 16)
        shards.append(d)
    return tuple(torch.cat([d[k] for d in shards]).to(device) for k in ("v", "w"))


def examples(data, idx):
    v, w = data
    shown, past, _, coarse, target = v[idx].unbind(1)
    return (shown, past, coarse, w[idx]), target


def energy(t):
    return t.float().flatten(1).square().mean(1)


def measure(base, error, delta):
    return torch.stack(
        [energy(base), energy(error), energy(delta), (delta * base).flatten(1).mean(1)],
        1,
    )


def stats(rows):
    base, err, power, dot = rows.double().unbind(1)
    ratio = err / base.clamp_min(1e-10)
    return {
        "n": len(base),
        "macro": ratio.mean().item(),
        "micro": (err.sum() / base.sum()).item(),
        "p90": ratio.quantile(0.90).item(),
        "wins": int((err < base).sum()),
        "cos": (dot / (base * power).sqrt().clamp_min(1e-10)).mean().item(),
        "optimal_gain": (dot.sum() / power.sum().clamp_min(1e-10)).item(),
    }


@torch.no_grad()
def score(net, dataset):
    values = []
    for k in range(0, len(dataset[0]), 16):
        inputs, target = examples(dataset, slice(k, k + 16))
        seen = inputs[0]
        delta = net(*inputs)
        fixed = apply(seen, delta, 0.0)
        values.append(
            measure(
                target.float() - seen.float(),
                target.float() - fixed.float(),
                fixed.float() - seen.float(),
            )
        )
    return stats(torch.cat(values).cpu())


def fit(variant, train, val, steps, device):
    torch.manual_seed(555)
    net = Repair(variant).to(device)
    g = torch.Generator(device=device).manual_seed(12904)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.02, fused=device == "cuda"
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.00008)
    started = time.monotonic()
    best = math.inf
    for step in range(1, steps + 1):
        idx = torch.randint(len(train[0]), (12,), device=device, generator=g)
        x, target = examples(train, idx)
        diff = target.float() - x[0].float()
        pred = net(*x)
        loss = (energy(pred - diff) / energy(diff).clamp_min(0.0002)).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        sched.step()
        if step == 1 or step % 200 == 0 or step == steps:
            s = score(net, val)
            record = dict(
                variant=variant,
                step=step,
                params=sum(p.numel() for p in net.parameters()),
                grad=norm.item(),
                loss=loss.item(),
                seconds=time.monotonic() - started,
                **s,
            )
            log("curve", record)
            if s["macro"] < best:
                best = s["macro"]
                saved = record
                torch.save(
                    {"variant": variant, "state": net.state_dict(), "step": step},
                    ROOT / f"{variant}.pt",
                )
    log("selection", saved)
    print(variant, saved, flush=True)
    return saved


def log(name, row):
    with (ROOT / (name + ".jsonl")).open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def main(source, steps, device):
    torch.backends.cuda.matmul.allow_tf32 = True
    src = ROOT.parent / source
    train, val = (data(src, k, device) for k in ("fit", "val"))
    print("loaded", len(train[0]), len(val[0]), flush=True)
    results = [fit(v, train, val, steps, device) for v in FAMILY]
    chosen = min(results, key=lambda a: a["macro"])
    name = chosen["variant"]
    path = ROOT / (name + ".pt")
    model = Repair(name).to(device)
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location=device)["state"]
    )
    audit = score(model.eval(), data(src, "audit", device))
    r = {
        "source": source,
        "manifest": digest(src / "manifest.jsonl"),
        "steps": steps,
        "train": len(train[0]),
        "chosen": chosen,
        "sha": digest(path),
        "audit": audit,
        "gate": max(audit["macro"], audit["micro"]) < 1,
        "release": False,
    }
    (ROOT / "complete.json").write_text(json.dumps(r, indent=2, allow_nan=False))
    print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="a14pairs")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(**vars(p.parse_args()))
