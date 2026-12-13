"""Compare the original renderer with the frozen first-second speech adapter."""

import json
import random

import fixed as f
import numpy as np
import torch
from adapters import AdapterBank
from cuepilot import (
    data,
    decode_pair,
    digest,
    features,
    network,
    rows,
    temporal_controls,
)
from fixed import timed
from inputs import ASSETS
from PIL import Image
from realtime.contracts import AudioChunk


def netload():
    source = f.ROOT.parent / "cue"
    info = json.loads((source / "complete.json").read_text())
    assert digest(data / "manifest.json") == info["manifest"]
    items, labels = rows()
    nets = {}
    for look in [0, 7]:
        path = source / f"cue{look}.pt"
        assert digest(path) == info[f"cue{look}"]["sha"]
        t = torch.load(path, map_location="cpu", weights_only=True)
        assert t["training_ids"] == [e["id"] for e in items if e["split"] == "train"]
        assert t["manifest"] == info["manifest"] and not t["safe_to_deploy"]
        net = network(look)
        net.load_state_dict(t["state"])
        nets[look] = net.eval()
    return info, items, labels, nets


def project(b, items):
    old = ASSETS / "mouth"
    meta = json.loads((old / "summary.json").read_text())
    assert set(meta["trained_examples"]) == {
        e["id"] for e in items if e["split"] == "train"
    }
    assert (
        digest(old / "adapter.pt")
        == meta["adapter_sha256"]
        == "c1aabf8e2ec13cbc75404e740849c5601938a3a771c1d30e1a2ec886ca32a36c"
        and meta["base_sha256"] == f.RELEASE
    )
    bank = AdapterBank.restore(
        old / "adapter.pt", b.modules.transformer.velocity_model, base_sha256=f.RELEASE
    ).eval()
    return bank


def pilot(b, info, items, labels, nets):
    bank = project(b, items)
    body = b.modules.transformer.velocity_model
    cases = [e for e in items if e["split"] == "validation"]
    assert len(cases) == 13
    for i, d in enumerate(cases):
        print("B", i, f.check_temp())
        ref, pcm = decode_pair(data / d["video"], d["start_frame"])
        folder = f.ROOT / f"case{i}"
        folder.mkdir()
        pic = folder / "ref.png"
        Image.fromarray(ref[0]).save(pic)
        b.open_session(pic)
        np.save(folder / "reference.npy", ref)
        vals = labels[d["id"]]["speech_activity"][:25]
        predictions = {
            f"cue{k}": (net(features(pcm, k)[0])[:, 0] > 0).int().tolist()
            for k, net in nets.items()
        }
        states = dict(
            oracle=vals,
            **predictions,
            rms=(features(pcm, 0)[1] > info["rms_threshold"]).int().tolist(),
            flip=[1 - t for t in predictions["cue0"]],
        )
        chunk = AudioChunk("private", 1, 0, pcm[:48000], 48000, pcm[48000:])
        keys = list(states)
        random.Random(1213 + i).shuffle(keys)
        results = {}
        for arm in ["base"] + (["noop"] if i == 0 else []) + keys:
            b.seed = 8100 + i
            b.reset()
            hook = None
            try:
                if arm == "noop":
                    hook = body.patchify_proj.register_forward_hook(
                        lambda m, a, o: o + torch.zeros_like(o)
                    )
                elif arm != "base":
                    bank.attach(body)
                    bank.features = temporal_controls(states[arm])[0].to(b.device)
                res, ms = timed(f.gen, b, chunk)
                results[arm] = {
                    "ms": ms,
                    "digest": f.hasharr(res.frames),
                    "rng": f.hasharr(b.generator.get_state()),
                    "profile": b.listening.current.profile,
                }
                if arm == "noop":
                    assert results[arm]["digest"] == results["base"]["digest"]
                else:
                    np.save(folder / (arm + ".npy"), res.frames)
            finally:
                if hook is not None:
                    hook.remove()
                bank.detach()
        assert (
            len({r["rng"] for r in results.values()})
            == len({r["profile"] for r in results.values()})
            == 1
        )
        f.append(
            "pilot.jsonl",
            {
                "i": i,
                "kind": d["kind"],
                "valid": vals,
                "states": states,
                "results": results,
            },
        )
    f.write("complete.json", {"n": len(cases), "noop": True, "release": False})


if __name__ == "__main__":
    with torch.inference_mode():
        inputs = netload()
        renderer = f.start()
        with f.sampler(renderer, 4):
            pilot(renderer, *inputs)
