"""Secondary diagnostic. Change only one component of the saved first-second test at a time."""

import json
import random
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from cuepilot import data, decode_pair, temporal_controls
from fixed import timed
from pilot import netload, project
from realtime.contracts import AudioChunk


@torch.inference_mode()
def main():
    prior = f.ROOT.parent / "pilot"
    assert (prior / "complete.json").is_file()
    records = list(map(json.loads, (prior / "pilot.jsonl").read_text().splitlines()))
    _info, items, labels, _nets = netload()
    b = f.start()
    with f.sampler(b, 4):
        bank = project(b, items)
        body = b.modules.transformer.velocity_model
        cases = [e for e in items if e["split"] == "validation"]
        assert len(records) == len(cases) == 13
        for i, (d, record) in enumerate(zip(cases, records)):
            print("isolating", i, f.check_temp())
            assert (
                record["i"] == i
                and record["valid"] == labels[d["id"]]["speech_activity"][:25]
            )
            ref, pcm = decode_pair(data / d["video"], d["start_frame"])
            folder = f.ROOT / f"case{i}"
            src = prior / f"case{i}"
            folder.mkdir()
            assert np.array_equal(ref, np.load(src / "reference.npy"))
            b.open_session(src / "ref.png")
            chunk = AudioChunk("private", 1, 0, pcm[:48000], 48000, pcm[48000:])
            controls = temporal_controls(record["states"]["cue0"])[0].to(b.device)
            result = {}
            arms = ["lora", "projection", "fixed", "cue0", "quiet_prompt"]
            random.Random(351 + i).shuffle(arms)
            for arm in arms:
                b.seed = 8100 + i
                b.reset()
                hook = None
                try:
                    if arm == "quiet_prompt":
                        pass
                    elif arm == "projection":
                        hook = body.patchify_proj.register_forward_hook(
                            lambda m, a, o, controls=controls: (
                                o + bank.state(controls).to(o.dtype)
                            )
                        )
                    else:
                        bank.attach(body)
                        bank.features = controls
                        if arm == "lora":
                            hook = bank.state.register_forward_hook(
                                lambda m, a, o: torch.zeros_like(o)
                            )
                        if arm == "fixed":
                            bank.features = temporal_controls([0] * 25)[0].to(b.device)
                    if arm == "quiet_prompt":
                        forced = replace(
                            b.listening.preview(chunk), profile="quiet", speech_chunks=0
                        )
                        with patch.object(
                            b.listening, "preview", lambda _x, forced=forced: forced
                        ):
                            res, ms = timed(f.gen, b, chunk)
                    else:
                        res, ms = timed(f.gen, b, chunk)
                    expected = record["results"]["cue0"]
                    assert f.hasharr(b.generator.get_state()) == expected["rng"]
                    assert b.listening.current.profile == (
                        "quiet" if arm == "quiet_prompt" else expected["profile"]
                    )
                    digest = f.hasharr(res.frames)
                    if arm == "cue0":
                        assert digest == expected["digest"]
                    result[arm] = {"ms": ms, "digest": digest}
                    np.save(folder / (arm + ".npy"), res.frames)
                finally:
                    if hook is not None:
                        hook.remove()
                    bank.detach()
            f.append(
                "pilot.jsonl",
                {
                    "i": i,
                    "kind": d["kind"],
                    "valid": record["valid"],
                    "results": result,
                },
            )
    f.write("complete.json", {"n": 13, "paired_reproductions": 13, "release": False})


if __name__ == "__main__":
    main()
