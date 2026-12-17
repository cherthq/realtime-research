"""CPU checks for the accelerated renderer and the offline comparisons."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from phase3.boundary import curve
from phase3.support import support


class DisplayConservation(unittest.TestCase):
    def test_all_steering_weights_conserve_the_cubic_group_mean(self):
        from phase3.detail import constrain, cubic

        rng = np.random.default_rng(1456)
        coeff = rng.normal(0.0, 0.005, (2, 25, 64))
        coeff[0] += cubic()
        copy = coeff.copy()
        limited = constrain(coeff, preserve_mean=True)
        half = constrain(coeff, preserve_mean=False)
        tile = rng.uniform(0, 255, (64, 17))
        base = cubic() @ tile
        for gate in (0.0, 0.3, 1.0):
            projected = (limited[0] + gate * limited[1]) @ tile
            np.testing.assert_allclose(
                projected.mean(0), base.mean(0), rtol=0, atol=1e-10
            )
            expected = (base + (coeff[0] + gate * coeff[1]) @ tile) / 2
            np.testing.assert_allclose(
                (half[0] + gate * half[1]) @ tile, expected, rtol=0, atol=1e-10
            )
        np.testing.assert_array_equal(coeff, copy)
        with self.assertRaises(ValueError):
            constrain(coeff[0], preserve_mean=True)
        coeff[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            constrain(coeff, preserve_mean=True)


class CodedReplay(unittest.TestCase):
    def test_only_compare_the_delivered_prefix(self):
        from copy import deepcopy
        from pathlib import Path
        from unittest.mock import patch

        from phase3.grid import compare_packets

        old = [
            {
                "mode": "source7",
                "name": name,
                "phase": phase,
                "input_sha": name,
                "sent_sha": name,
                "packets": [[0, 16, 0, 0, 0, 0, 1], [16, 16, 1, 0, 0, 0, 1]],
                "video_digests": ["frame0", "frame1"],
                "events": [],
            }
            for phase in range(0, 32, 4)
            for name in ("a", "b", "c")
        ]
        new = [dict(deepcopy(x), mode="exact7") for x in old]

        def compare():
            with patch("phase2.analyze.rows", return_value=old + new):
                return compare_packets(Path("."), ("run", "source7"), ("run", "exact7"))

        new[0]["packets"][1][2] = 0
        new[1]["video_digests"][1] = "different"
        new[2]["events"] = [{"event": "replaced", "sent": 1, "at": 16}]
        data = compare()
        self.assertEqual(data.compared.sum(), 47)
        self.assertEqual(data.equal.sum(), 46)
        self.assertEqual(data.whole.sum(), 23)
        self.assertEqual(data.same_watermark.sum(), 23)
        new[0]["sent_sha"] = "changed"
        with self.assertRaisesRegex(ValueError, "Audio changed"):
            compare()
        new[0]["sent_sha"] = "a"
        new.append(new[2])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare()
        new.pop()
        new[-1]["video_digests"].pop()
        with self.assertRaisesRegex(ValueError, "Missing delivered"):
            compare()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs Torch")
class QuarterDecoderSupport(unittest.TestCase):
    def setUp(self):
        import torch

        self.z = torch.arange(8, dtype=torch.bfloat16).view(1, 1, 8, 1, 1)
        self.pcm = np.arange(15, dtype=np.int16)

    def test_only_unqueried_tail_can_change(self):
        import torch

        from phase3.quarter import Support

        for method, value in [("qLast", 5), ("qMix", 5.5), ("qDraft", 6)]:
            f = Support(method, 1, self.pcm, None)
            z = self.z.clone()
            self.assertIs(f.fill(z, 0, 8), z)
            z[:, :, 6:] = -10
            old = z.clone()
            draft = f.next
            caller = np.arange(8, 23, dtype=np.int16)
            second = Support(method, 1, caller, draft)
            out = second.fill(z, 8, 16)
            self.assertEqual(out[0, 0, 6, 0, 0], value)
            self.assertTrue(torch.equal(out[:, :, :6], z[:, :, :6]))
            self.assertTrue(torch.equal(z, old))
            z[:, :, 6] = 3
            third = Support(method, 1, caller, second.next)
            y = third.fill(z, 16, 24)
            self.assertTrue(torch.equal(y[:, :, :7], z[:, :, :7]))
            self.assertEqual(
                y[0, 0, 7, 0, 0], {"qLast": 3, "qMix": 5, "qDraft": 7}[method]
            )
            self.assertIsNone(third.next)
            self.assertIs(Support(method, 1, caller, None).fill(z, 24, 32), z)

    def test_interruption_discards_estimate_without_mutating_saved_branch(self):
        from phase3.quarter import Support

        f = Support("qDraft", 11, self.pcm, None)
        f.fill(self.z, 0, 8)
        actual = np.arange(8, 23, dtype=np.int16)
        self.pcm.fill(0)
        for epoch, x in [(12, actual), (11, actual + 1)]:
            branch = Support("qDraft", epoch, x, f.next)
            got = branch.fill(self.z, 8, 16)
            self.assertEqual(got[0, 0, 6, 0, 0], 5)
            self.assertIsNone(branch.next)
        retry = Support("qDraft", 11, actual, f.next)
        self.assertEqual(retry.fill(self.z, 8, 16)[0, 0, 6, 0, 0], 6)
        self.assertIs(retry.next, f.next)
        changed = Support("qDraft", 12, actual, retry.next)
        self.assertEqual(changed.fill(self.z, 16, 24)[0, 0, 7, 0, 0], 6)

    def test_checkpoint_uses_the_same_token_grid_at_both_sizes(self):
        from phase2 import video_block_tokens

        self.assertEqual(video_block_tokens(512, 384), 768)
        self.assertEqual(video_block_tokens(640, 480), 1200)
        self.assertEqual(video_block_tokens(768, 576), 1728)
        for size in ((0, 384), (512, 383), (639, 480)):
            with self.assertRaises(ValueError):
                video_block_tokens(*size)

    def test_invalid_stride_and_window_are_rejected(self):
        from phase3.quarter import Support

        with self.assertRaises(ValueError):
            Support("qLast", 1, self.pcm[:-1], None)
        with self.assertRaises(ValueError):
            Support("qDraft", 1, self.pcm, None).fill(self.z, 0, 16)


class PrivateWavPreview(unittest.TestCase):
    def test_gallery_rejects_different_audio_and_missing_pairs(self):
        import json
        import tempfile
        from pathlib import Path

        from phase3 import review

        ids = list(review.PORTRAITS)
        order = ids + ids[:1]
        stats = {"steps": [None] + [1.0] * 63}
        calls = [
            {
                "portrait": key,
                "previous": "a" + key,
                "combined": "b" + key,
                "before": stats,
                "after": stats,
            }
            for key in order
        ]
        common = {
            "waveform": "first",
            "samples": 48000,
            "ticks": 64,
            "seed": 11,
            "lead": 16,
            "order": order,
        }
        done = {
            "calls": calls,
            "checkpoint_exact": True,
            "state_equal": True,
            "displayed": sum((89 + i) % 25 != 24 for i in range(64)),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for job, width in [("cycle", 512), ("cyclewide", 640)]:
                d = root / job
                d.mkdir()
                for key in ids:
                    (d / (key + ".mp4")).touch()
                p = d / "protocol.json"
                plan = dict(common, width=width, height=width * 3 // 4)
                p.write_text(json.dumps(plan))
                (d / "complete.json").write_text(json.dumps(done))
            page = review.build(root, "cycle", section="gallery")
            self.assertIn("eight portraits", page.read_text(encoding="utf8"))
            self.assertEqual(len(json.loads(review.gallery(root))), 16)
            p.write_text(json.dumps(dict(plan, waveform="other")))
            with self.assertRaises(ValueError):
                review.gallery(root)
            p.write_text(json.dumps(plan))
            (d / (key + ".mp4")).unlink()
            with self.assertRaises(FileNotFoundError):
                review.gallery(root)

    def test_preview_scorer_holds_last_played_image_at_absent_ticks(self):
        from phase3.score_gallery import visible

        self.assertEqual(visible(7, [0, 1, 3, 4, 5]).tolist(), [0, 1, 1, 2, 3, 4, 4])
        for bad in ([1, 2, 3], [0, 1, 1, 2], [0, 7], [], [0.0, 1.5]):
            with self.assertRaises(ValueError):
                visible(7, bad)

    def test_timings_pair_real_halves(self):
        from phase3.preview import packet_costs

        costs = packet_costs([640, 310, 250, 700])
        self.assertEqual(costs["late"], 1)
        self.assertEqual(costs["block_p95_ms"], 950)
        for invalid in ([], [2], [3, np.nan], [1, 0], [3, -9], [[6, 9]]):
            with self.assertRaises(ValueError):
                packet_costs(invalid)

    def test_same_reference_restored_after_other_callers(self):
        from phase3.preview import compare_cycle

        first = {"portrait": "a", "previous": "h", "combined": "i"}
        next_call = {"portrait": "b", "previous": "j", "combined": "k"}
        sequence = ["a", "b", "a"]
        compare_cycle([first, next_call, first], sequence)
        for altered in (
            [first, next_call],
            [first, {**first, "portrait": "b"}, first],
            [first, next_call, {**first, "combined": "k"}],
            [first, next_call, {**first, "previous": "changed"}],
        ):
            with self.assertRaises(ValueError):
                compare_cycle(altered, sequence)

    def test_summary_preserves_changes_at_window_boundaries(self):
        from phase3.preview import raw_stats

        rgb = np.zeros((17, 4, 4, 3), np.uint8)
        rgb[:, :, 2:] += 60
        rgb[16] += 40
        s = raw_stats(rgb)
        self.assertAlmostEqual(s["step95"], 10, places=4)
        self.assertAlmostEqual(s["detail"], 10, places=4)

    @staticmethod
    def sample(dest, samples, channels=1, rate=48000):
        import wave

        with wave.open(str(dest), "wb") as w:
            w.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
            w.writeframes(samples.astype("<i2").tobytes())

    def test_every_sample_kept_including_off_grid_tail(self):
        import tempfile
        from pathlib import Path

        from phase3 import preview as p

        with tempfile.TemporaryDirectory() as d:
            audio = Path(d) / "clip.wav"
            for n in [12000, 32 * 1920, 32 * 1920 + 1, 16 * 48000]:
                a = np.arange(n, dtype="<i2")
                self.sample(audio, a)
                x, ticks, got = p.signal(audio)
                self.assertEqual(ticks % 32, 0)
                self.assertEqual(len(x), (ticks + 7) * 1920)
                self.assertEqual(n, got)
                start = 16 * 1920
                self.assertFalse(x[:start].any())
                np.testing.assert_array_equal(x[start : start + n], a)
                self.assertGreaterEqual(len(x) - start - n, 23 * 1920)
                self.assertFalse(x[start + n :].any())

    def test_wrong_format_truncation_and_silence(self):
        import tempfile
        from pathlib import Path

        from phase3.preview import signal

        with tempfile.TemporaryDirectory() as d:
            audio = Path(d) / "clip.wav"
            a = np.ones(48000, dtype="<i2")
            for args in [
                (a, 2),
                (a, 1, 24000),
                (a[:11999],),
                (np.tile(a, 17),),
                (0 * a,),
            ]:
                self.sample(audio, *args)
                with self.assertRaises(ValueError):
                    signal(audio)
            self.sample(audio, a)
            audio.write_bytes(audio.read_bytes()[:-2])
            with self.assertRaises(ValueError):
                signal(audio)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ScheduleTest(unittest.TestCase):
    def test_warmup_changes_only_the_current_image_condition(self):
        import torch

        from phase3.warm_channel import ActiveTokens, feedback

        torch.manual_seed(413)
        ref = torch.randn(1, 8, 1, 2, 3)
        seq = torch.randn(1, 8, 4, 2, 3)
        near, gain, amount = feedback(ref, seq, 1)
        away, _, _ = feedback(ref, seq, -1)
        self.assertLessEqual(gain, 0.25)
        self.assertAlmostEqual(amount, 0.10, places=6)
        torch.testing.assert_close(near + away, 2 * ref)
        reordered, _, _ = feedback(ref, seq.flip(2), 1)
        torch.testing.assert_close(near, reordered)
        a, b = ref.flatten(2).transpose(1, 2), near.flatten(2).transpose(1, 2)
        swap = ActiveTokens(a, b)
        value = torch.zeros(1, 18, 8)
        value[:, -6:] = a
        copy = value.clone()
        x = swap(value)
        torch.testing.assert_close(value, copy)
        torch.testing.assert_close(x[:, :12], copy[:, :12])
        torch.testing.assert_close(x[:, -6:], b)
        for bad in (value[:, 1:], value.add(1), value.neg()):
            with self.assertRaises(ValueError):
                swap(bad)
        for data in (seq[:, :, :3], seq * float("nan"), ref.repeat(1, 1, 4, 1, 1)):
            with self.assertRaises(ValueError):
                feedback(ref, data, 1)

    def test_zero_projection_is_not_assumed_on_a_new_checkpoint(self):
        from dataclasses import make_dataclass

        import torch

        from phase3.condition import InactiveChannel
        from phase3.warm_channel import ActiveTokens, SharedProjection

        Modality = make_dataclass(
            "Modality", ["channel_condition", "latent"], frozen=True
        )
        proj = torch.nn.Linear(4, 6, bias=False).eval()
        gate = torch.nn.Linear(6, 6).eval()
        patch = torch.nn.Linear(4, 6).eval()
        owner = SimpleNamespace(
            channel_condition_proj=proj,
            channel_condition_gate=gate,
            patchify_proj=patch,
            prepare=lambda mod: mod,
        )
        model = SimpleNamespace(
            training=False,
            video_args_preprocessor=SimpleNamespace(simple_preprocessor=owner),
        )
        with self.assertRaises(ValueError):
            InactiveChannel(model)
        with torch.inference_mode():
            for layer in (proj, gate):
                for value in layer.parameters():
                    value.zero_()
            skip = InactiveChannel(model)
            source = torch.randn(1, 4, 4)
            x = torch.cat(
                [torch.zeros_like(source), torch.zeros_like(source), source], 1
            )
            v = Modality(x, x)
            with skip.install(model):
                self.assertIsNone(owner.prepare(v).channel_condition)
                self.assertIsNotNone(
                    owner.prepare(Modality(x * float("nan"), x)).channel_condition
                )
            self.assertIs(owner.prepare(v), v)
            self.assertEqual(
                skip.stats(), {"project": 24, "gate": 42, "omitted": 1, "ordinary": 1}
            )
            bank = SharedProjection(
                model, replacement=ActiveTokens(source, source * 1.1)
            )
            with bank.install(model):
                y = owner.channel_condition_proj(x)
                self.assertEqual(
                    y.data_ptr(), owner.channel_condition_proj(x).data_ptr()
                )
            self.assertEqual(int(y[:, :8].count_nonzero()), 0)
            self.assertGreater(int(y[:, 8:].count_nonzero()), 0)
            self.assertAlmostEqual(bank.stats()["relative_norm"], 0.01, 6)
            proj.weight[0, 0] = 0.01
            with self.assertRaises(ValueError), skip.install(model):
                pass
            with self.assertRaises(ValueError):
                InactiveChannel(model)

    def test_channel_cache_is_scoped_exact_and_read_only(self):
        import torch

        from phase3.condition import ReferenceChannel, projected

        for gated in (False, True):
            proj = torch.nn.Linear(4, 8).eval()
            gate = torch.nn.Linear(8, 8).eval() if gated else None
            prep = SimpleNamespace(
                channel_condition_proj=proj, channel_condition_gate=gate
            )
            model = SimpleNamespace(
                training=False,
                video_args_preprocessor=SimpleNamespace(simple_preprocessor=prep),
            )
            memo = ReferenceChannel(model)
            with self.assertRaises(ValueError), memo.install(model):
                pass
            with torch.inference_mode():
                v = torch.randn(1, 12, 4)
                with memo.install(model):
                    self.assertIsNone(prep.channel_condition_gate)
                    draw = prep.channel_condition_proj
                    y = draw(v)
                    self.assertTrue(torch.equal(y, projected(proj, gate, v)))
                    self.assertEqual(draw(v.clone()).data_ptr(), y.data_ptr())
                    v[:, 0] += 1
                    self.assertTrue(torch.equal(draw(v), projected(proj, gate, v)))
                    a = torch.zeros_like(v)
                    self.assertTrue(torch.equal(draw(a), projected(proj, gate, a)))
                    self.assertEqual(memo.stats()["hits"], 1)
                    self.assertEqual(memo.stats()["fills"], 1)
                    self.assertEqual(memo.stats()["bypass"], 2)
                    with self.assertRaises(ValueError), memo.install(model):
                        pass
                self.assertIs(prep.channel_condition_proj, proj)
                self.assertIs(prep.channel_condition_gate, gate)
                with self.assertRaises(RuntimeError), memo.install(model):
                    raise RuntimeError("cancelled")
                self.assertIs(prep.channel_condition_proj, proj)
                self.assertIs(prep.channel_condition_gate, gate)
                proj.train()
                with self.assertRaises(ValueError), memo.install(model):
                    pass

    def test_signature_includes_both_modalities_and_sign(self):
        import torch

        from phase3.schedule_cache import coordinates

        def request():
            return SimpleNamespace(
                latent=torch.zeros(1, 12, 4),
                positions=torch.zeros(1, 3, 12, 2),
                timesteps=torch.ones(1, 12),
                sigma=torch.tensor([0.5]),
            )

        v, a = request(), request()
        metadata, reference = coordinates(v, a)
        v.latent.fill_(22)
        self.assertTrue(torch.equal(reference, coordinates(v, a)[1]))
        for m in (v, a):
            for field in ("timesteps", "sigma", "positions"):
                x = getattr(m, field)
                org = x.clone()
                x.mul_(-1)
                self.assertFalse(torch.equal(reference, coordinates(v, a)[1]))
                x.copy_(org)
        a.sigma = a.sigma.to(torch.float64)
        self.assertNotEqual(metadata, coordinates(v, a)[0])

    @unittest.skipUnless(
        importlib.util.find_spec("ltx_core"), "requires pinned AvatarForever"
    )
    def test_pinned_preprocessors_keep_content_live(self):
        from dataclasses import fields, replace

        import torch
        from ltx_core.model.transformer.modality import Modality
        from ltx_core.model.transformer.rope import LTXRopeType
        from ltx_core.model.transformer.transformer_args import (
            MultiModalTransformerArgsPreprocessor,
        )

        from phase3.schedule_cache import Schedule

        def embed(x, hidden_dtype):
            values = x[:, None].expand(-1, 24).to(hidden_dtype)
            return values * 2, values

        def build(video):
            return MultiModalTransformerArgsPreprocessor(
                patchify_proj=torch.nn.Linear(4, 24),
                adaln=embed,
                prompt_adaln=embed if video else None,
                cross_scale_shift_adaln=embed,
                cross_gate_adaln=embed,
                inner_dim=24,
                max_pos=[32, 32, 32] if video else [32],
                num_attention_heads=2,
                cross_pe_max_pos=32,
                use_middle_indices_grid=True,
                audio_cross_attention_dim=24,
                timestep_scale_multiplier=1000,
                double_precision_rope=False,
                positional_embedding_theta=10000,
                rope_type=LTXRopeType.SPLIT,
                av_ca_timestep_scale_multiplier=1,
                channel_condition_proj=torch.nn.Linear(4, 24) if video else None,
            )

        torch.manual_seed(17)
        left, right = build(True), build(False)
        model = SimpleNamespace(
            training=False, video_args_preprocessor=left, audio_args_preprocessor=right
        )

        def inp(n, d):
            return Modality(
                latent=torch.randn(1, n, 4),
                sigma=torch.tensor([0.9]),
                timesteps=torch.ones(1, n, 1),
                positions=torch.rand(1, d, n, 2),
                context=torch.randn(1, 2, 24),
                channel_condition=torch.randn(1, n, 4) if d == 3 else None,
            )

        v, a = inp(12, 3), inp(6, 1)
        memo = Schedule(model)
        # The same multimodal preprocessor can use the projection cache
        # underneath schedule reuse. The second input is a different portrait.
        from phase3.condition import ReferenceChannel

        left.simple_preprocessor.channel_condition_proj.eval()
        left.simple_preprocessor.channel_condition_gate = torch.nn.Linear(24, 24).eval()
        reference_cache = ReferenceChannel(model)
        with torch.inference_mode():
            for j in range(4):
                # Change latent, prompt and image every time. Change the geometry
                # or diffusion noise on just two of the eight individual calls.
                calls = []
                for step in range(2):
                    video = replace(
                        v,
                        latent=v.latent + j,
                        channel_condition=v.channel_condition - j,
                        positions=v.positions + int((j, step) == (1, 0)),
                        context=v.context + j,
                        timesteps=v.timesteps - step * 0.4,
                        ar_current_slice=slice(1, j + 1),
                    )
                    audio = replace(
                        a, sigma=a.sigma + int((j, step) == (2, 1)), latent=a.latent - j
                    )
                    calls.append(
                        (
                            video,
                            audio,
                            left.prepare(video, audio),
                            right.prepare(audio, video),
                        )
                    )
                with memo.install(model), reference_cache.install(model):
                    for video, audio, lv, ra in calls:
                        ab = left.prepare(video, audio), right.prepare(audio, video)
                        for result, expected in zip(ab, (lv, ra), strict=True):
                            for f in fields(result):
                                new, old = (
                                    getattr(result, f.name),
                                    getattr(expected, f.name),
                                )
                                if isinstance(new, (torch.Tensor, tuple)):
                                    torch.testing.assert_close(new, old, rtol=0, atol=0)
                                else:
                                    self.assertEqual(new, old)
            self.assertEqual(
                (reference_cache.hits, reference_cache.misses, reference_cache.changes),
                (1, 1, 6),
            )
            self.assertEqual((memo.hit, memo.miss, memo.changed), (4, 2, 2))
            self.assertGreater(memo.stats()["schedule_bytes"], 0)
            with self.assertRaises(ValueError), memo.install(model):
                left.prepare(video, audio)
            self.assertNotIn("prepare", left.__dict__)


class DirectionalTest(unittest.TestCase):
    @staticmethod
    def setup(orient):
        from phase3 import detail, directional

        x = np.random.default_rng(121).normal(size=(40, 60))
        y = detail.project(x, detail.cubic())
        return directional.fit([(x, y)], orient=orient), x

    def test_orientation_bound_and_precision(self):
        from phase3 import detail, directional

        for orient in (False, True):
            w, x = self.setup(orient)
            ramp = np.vstack([np.ones(64), np.indices((8, 8)).reshape(2, -1)])
            delta = w.copy()
            delta[0] -= detail.cubic()
            np.testing.assert_allclose(delta @ ramp.T, 0.0, atol=1e-9)
            gates = directional.descriptor(detail.tiles(x, 8, 4).reshape(-1, 64))
            self.assertTrue(
                (np.linalg.norm(gates[:, 2:], axis=1) <= gates[:, 1] + 1e-9).all()
            )
            residual = np.einsum("nb,bij->nij", gates[:, : len(w)], delta)
            self.assertLessEqual(abs(residual).sum(2).max(), 0.651)
        with self.assertRaises(ValueError):
            directional.fit([(x, x)], orient=False)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_strength_head_uses_one_gate_for_all_color_channels(self):
        import torch

        from phase3 import detail, directional

        bank, _ = self.setup(False)
        layer = detail.OutputHead(bank, "cpu")
        with self.assertRaises(ValueError):
            detail.OutputHead(bank, "cpu", temporal=True)
        rng = np.random.default_rng(123)
        x = torch.tensor(rng.integers(30, 200, (3, 24, 16), dtype=np.uint8))
        rgb = torch.stack((x, x + 9, x + 17), dim=-1)
        result = layer(rgb)
        self.assertEqual(tuple(result.shape), (3, 30, 20, 3))
        gray = directional.predict(
            x.float(), torch.tensor(bank, dtype=torch.float32)
        ).round()
        torch.testing.assert_close(result[..., 0].float(), gray, rtol=0, atol=1)
        for c, d in enumerate([0, 9, 17]):
            torch.testing.assert_close(result[..., c].float(), gray + d, rtol=0, atol=1)
        torch.testing.assert_close(
            layer(rgb.float() / 127.5 - 1, normalized=True), result, rtol=0, atol=1
        )
        self.assertTrue(torch.equal(layer(rgb[:1]), result[:1]))
        with self.assertRaises(ValueError):
            directional.predict(x.float()[:, None], torch.tensor(bank))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_prediction_agrees_with_calibration_and_has_no_hidden_state(self):
        import torch

        from phase3 import detail, directional

        for orient in (False, True):
            w, x = self.setup(orient)
            p = detail.tiles(np.pad(x, 2, mode="edge"), 8, 4).reshape(-1, 64)
            a = directional.descriptor(p)[:, : len(w)]
            ref = (
                np.einsum("nb,bij,nj->ni", a, w, p)
                .reshape(10, 15, 5, 5)
                .transpose(0, 2, 1, 3)
                .reshape(50, 75)
            )

            def render(v, w=w):
                batch = torch.tensor(np.stack([v, v * 0, v]), dtype=torch.float32)
                y = directional.predict(batch, torch.tensor(w, dtype=torch.float32))
                self.assertTrue(torch.equal(y[0], y[2]))
                self.assertEqual(float(y[1].abs().max()), 0.0)
                return y[0].numpy()

            np.testing.assert_allclose(render(x), ref, atol=2e-6)
            np.testing.assert_allclose(render(np.rot90(x)), np.rot90(ref), atol=2e-6)
            np.testing.assert_allclose(render(x[:, ::-1]), ref[:, ::-1], atol=2e-6)


class InitialNoiseTest(unittest.TestCase):
    def test_periodic_motion_and_balanced_lags(self):
        from phase3.noise_anchor import repetition

        t = np.arange(192)
        quiet = (64 <= t) & (t < 96)
        # Altering any silent sample must not change a pair or its derivative.
        traces = np.sin(2 * np.pi * t[:, None] * np.arange(1, 4)[None, :] / 8)
        old = repetition(traces, quiet)
        self.assertEqual(old["n"], 140)
        self.assertAlmostEqual(old["gap8"], 1.0)
        self.assertGreater(old["gap_delta"], 0.25)
        traces[quiet] = 1000.0
        self.assertEqual(old, repetition(traces, quiet))
        with self.assertRaises(ValueError):
            repetition(np.zeros_like(traces), quiet)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_noise_preserves_dynamic_subspace(self):
        import torch

        from phase3.noise_anchor import combine

        gen = torch.Generator().manual_seed(153)
        z, fixed = torch.randn(2, 32, 768, 12, generator=gen)
        original = z.clone()
        seed = torch.get_rng_state()
        self.assertIs(combine(z, fixed, "balance"), z)
        shared = combine(z, fixed, "repeatZ")
        torch.testing.assert_close(shared, (0.75**0.5) * z + 0.5 * fixed)
        self.assertAlmostEqual(shared.std().item(), 1.0, delta=0.01)
        dc = combine(z, fixed, "meanZ")
        self.assertAlmostEqual(dc.std().item(), 1.0, delta=0.01)

        def temporal(v):
            return v.unflatten(1, (4, -1))

        torch.testing.assert_close(temporal(dc).mean(1), temporal(shared).mean(1))
        torch.testing.assert_close(
            torch.diff(temporal(dc), dim=1), torch.diff(temporal(z), dim=1)
        )
        torch.testing.assert_close(z, original)
        self.assertTrue(torch.equal(seed, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            combine(z[:, :3], fixed[:, :3], "balance")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_restore_and_scoping(self):
        from unittest.mock import patch

        import torch

        from phase3.noise_anchor import TOKENS, Prior, combine

        def fake(z, **kwargs):
            return SimpleNamespace(latent=z.clone()), None

        worker = SimpleNamespace(noise_video_state=fake)
        fixed = torch.randn(1, 3 * TOKENS, 4, dtype=torch.bfloat16)
        fresh = fixed.flip(1)
        model = Prior()
        with patch.dict("sys.modules", history=SimpleNamespace(worker=worker)):
            with model.use():
                for n in (1, 2, 3):
                    worker.noise_video_state(fixed[:, : n * TOKENS], conditionings=[])
            with model.use("meanZ"):
                for _ in range(2):
                    output, _ = worker.noise_video_state(fresh, conditionings=[])
                    torch.testing.assert_close(
                        output.latent[:, :-TOKENS], fresh[:, :-TOKENS]
                    )
                    torch.testing.assert_close(
                        output.latent[:, -TOKENS:],
                        combine(fresh[:, -TOKENS:], fixed[:, -TOKENS:], "meanZ"),
                    )
            with self.assertRaises(ValueError), model.use("repeatZ"):
                worker.noise_video_state(fresh, conditionings=["image"])
            self.assertIs(worker.noise_video_state, fake)


def toy(signal, radius, stride):
    """Nonlinear symmetric stack, residual path and LTX first-sample trim."""
    y = signal
    for _ in range(radius):
        v = np.pad(y, 1, mode="edge")
        y = np.sin(v[:-2] + 0.8 * v[1:-1] - 0.2 * v[2:])
    if radius == 2:
        y = y + signal
    # Make each temporal subpixel distinct to catch phase shifts.
    return (y[:, None] + np.arange(stride) * 0.4).reshape(-1)[stride - 1 :]


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class AnchorCacheTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("ltx_core"), "requires pinned AvatarForever"
    )
    def test_with_upstream_transformer_blocks(self):
        """Use tiny channel widths but the real 48-layer, four-path token layout."""
        import torch
        from ltx_core.model.transformer.ar_feature_cache import ARFeatureCache
        from ltx_core.model.transformer.attention import PytorchAttention
        from ltx_core.model.transformer.model import LTXModel
        from ltx_core.model.transformer.transformer import (
            BasicAVTransformerBlock,
            TransformerConfig,
        )
        from ltx_core.model.transformer.transformer_args import TransformerArgs

        from phase3.reference_bank import (
            ACTIONS,
            SIZES,
            Contents,
            FixedFirst,
            first,
            portion,
        )

        if not hasattr(LTXModel, "_process_transformer_blocks_with_ar_feature_cache"):
            self.skipTest("Upstream installation lacks the pinned cache")
        torch.manual_seed(614)
        ref = {}
        captured = {}
        trial = FixedFirst()
        trial.short = False

        def attention(slot):
            call = PytorchAttention()

            def run(q, k, v, heads, mask=None):
                if trial.short:
                    q, k, v = trial.prepare(
                        None, (0, slot), SIZES[slot % 4] * 2, q, k, v
                    )
                elif slot not in captured:
                    captured[slot] = (
                        first(k, SIZES[slot % 4], 3),
                        first(v, SIZES[slot % 4], 3),
                    )
                return call(q, k, v, heads, mask)

            return run

        dim = 16
        cfg = TransformerConfig(dim, 1, dim, dim)
        src = SimpleNamespace(transformer_blocks=[])

        def inputs(n):
            x = torch.randn(1, 3 * n, dim)
            angle = x * 0.1
            pe = angle.cos(), angle.sin()
            return TransformerArgs(
                x=x,
                context=torch.randn(1, 5, dim),
                context_mask=None,
                timesteps=0.05 * torch.randn(1, 3 * n, 6 * dim),
                embedded_timestep=x * 0.1,
                positional_embeddings=pe,
                cross_positional_embeddings=pe,
                cross_scale_shift_timestep=0.1 * torch.randn(1, 1, 4 * dim),
                cross_gate_timestep=0.1 * torch.randn(1, 1, dim),
                enabled=True,
                ar_current_slice=slice(2 * n, 3 * n),
            )

        def run(v, a, cache, prefix, result):
            return LTXModel._process_transformer_blocks_with_ar_feature_cache(
                src, v, a, None, cache
            )

        with torch.inference_mode():
            for i in range(48):
                block = BasicAVTransformerBlock(
                    i, cfg, cfg, attention_function=PytorchAttention()
                )
                for name, parameter in block.named_parameters():
                    if "scale_shift_table" in name:
                        parameter.uniform_(-0.10, 0.10)
                for j, name in enumerate(
                    (
                        "attn1",
                        "audio_attn1",
                        "audio_to_video_attn",
                        "video_to_audio_attn",
                    )
                ):
                    getattr(block, name).attention_function = attention(4 * i + j)
                src.transformer_blocks.append(block.eval())
            video, audio = inputs(768), inputs(32)
            base, test = ARFeatureCache(), ARFeatureCache()
            left = run(video, audio, base, None, {})
            for i, block in enumerate(base.block_caches):
                for j, path in enumerate(ACTIONS):
                    ref[4 * i + j] = first(
                        getattr(block, path + "_history"), SIZES[j], 2
                    )
            trial.reference_slot = Contents(None, None, None, ref, captured)
            right = trial.compute(0, run, video, audio, test, None, {})
            for a, b, n in zip(left, right, (768, 32), strict=True):
                torch.testing.assert_close(
                    a.x[:, n:], b.x[:, n:], rtol=0.0001, atol=0.0001
                )
            for a, b in zip(
                run(video, audio, base, None, {}),
                run(video, audio, test, None, {}),
                strict=True,
            ):
                torch.testing.assert_close(a.x, b.x, rtol=0.0001, atol=0.0001)
            solo = ARFeatureCache()
            run(
                portion(video, 768, solo=True),
                portion(audio, 32, solo=True),
                solo,
                None,
                {},
            )
            self.assertEqual(
                solo.block_caches[-1].video_self_history.shape, (1, 768, dim)
            )

    @staticmethod
    def inputs(n):
        import torch

        from phase3.reference_bank import SIZES, SLOTS, Contents

        home = SimpleNamespace(
            reference=object(), sigmas=object(), prompt_contexts={"speaking": object()}
        )
        history = {
            i: torch.full((1, SIZES[i % 4], 2), float(n), dtype=torch.bfloat16)
            for i in SLOTS
        }
        kv = {i: (x.clone() + 1, x.clone() + 2) for i, x in history.items()}
        return home, Contents(
            home.reference, home.sigmas, home.prompt_contexts["speaking"], history, kv
        )

    def test_anchor_has_distinct_storage_and_refuses_cross_call(self):
        import torch

        from phase3.reference_bank import FixedFirst

        layer = FixedFirst()
        layer.group_rows = layer.affine = layer.projected = layer.reuse_history = (
            layer.cue_cache
        ) = False
        one, a = self.inputs(0)
        two, b = self.inputs(4)
        layer.stage(one, a)
        layer.reference_slot.verify(one, "speaking")
        target = layer.reference_slot.projected[0][0]
        address = target.data_ptr()
        self.assertNotEqual(address, a.projected[0][0].data_ptr())
        with self.assertRaises(ValueError):
            layer.stage(two, a)
        layer.stage(two, b)
        layer.reference_slot.verify(two, "speaking")
        self.assertEqual(address, layer.reference_slot.projected[0][0].data_ptr())
        self.assertTrue(torch.all(target == 5))
        self.assertTrue(torch.all(a.projected[0][0] == 1))
        with self.assertRaises(ValueError):
            layer.reference_slot.verify(one, "speaking")
        with self.assertRaises(ValueError):
            layer.reference_slot.verify(two, "quiet")
        two.sigmas = object()
        with self.assertRaises(ValueError):
            layer.reference_slot.verify(two, "speaking")
        b.projected.pop(190)
        with self.assertRaises(ValueError):
            layer.reference_slot.stage(b)

    def test_static_anchor_never_replaces_recent_or_active_queries(self):
        import torch

        from phase3.reference_bank import (
            ACTIONS,
            SIZES,
            FixedFirst,
            finish_groups,
            first,
            history_position,
        )

        _, bank = self.inputs(1)
        layer = FixedFirst()
        layer.reference_slot = bank
        layer.short = True
        slots = []
        for i in range(48):
            raw = SimpleNamespace()
            for j, name in enumerate(ACTIONS):
                width = SIZES[j]
                x = torch.full((1, 2 * width, 2), float(5 + i), dtype=torch.bfloat16)
                q = object()
                qout, k, v = layer.prepare(
                    None, (0, 4 * i + j), 2 * width, q, x, x + 10
                )
                self.assertIs(q, qout)
                self.assertTrue(torch.equal(x, k[:, width:]))
                self.assertTrue(torch.equal(x + 10, v[:, width:]))
                self.assertTrue(torch.all(k[:, :width] == 2))
                self.assertTrue(torch.all(v[:, :width] == 3))
                setattr(raw, name + "_history", first(x, width, 2))
            slots.append(raw)

        def args(n):
            v = torch.arange(3 * n).reshape(1, 1, -1, 1)
            a = v[:, 0]
            return SimpleNamespace(
                positional_embeddings=(v, v + 1), cross_positional_embeddings=(a, a + 1)
            )

        finish_groups(
            SimpleNamespace(populated=True, block_caches=slots),
            bank,
            args(768),
            args(32),
        )
        for i, output in enumerate(slots):
            for j, name in enumerate(ACTIONS):
                w = SIZES[j]
                current = getattr(output, name + "_history")
                self.assertTrue(torch.all(current[:, :w] == 1))
                self.assertTrue(torch.all(current[:, w:] == 5 + i))
                pe = getattr(output, name + "_history_pe")
                self.assertTrue(torch.equal(pe[0].flatten(), torch.arange(w * 2)))
        with self.assertRaises(ValueError):
            history_position(args(768).positional_embeddings, 32)
        with self.assertRaises(ValueError):
            layer.prepare(None, (1, 0), 1536, q, x, x)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class QuietDisplayTests(unittest.TestCase):
    def test_listener_locates_moving_cheeks_and_ignores_unsent_tail(self):
        import torch

        from phase3.idle_match import Listener
        from phase3.quiet_history import WARM

        g = torch.Generator().manual_seed(997)
        key = torch.randn((1, 8, 1, 96, 128), generator=g)
        x = key.expand(-1, -1, 33, -1, -1).clone()
        x[:, :, 17:] = 50
        state = Listener("follow")
        for _ in range(WARM):
            state, y, active = state.advance(x, True, True)
            self.assertFalse(active)
            self.assertIs(y, x)
        self.assertTrue(torch.equal(state.pending, key[:, :, 0]))
        locked = state.commit(None, lambda _: [250, 218, 54])
        frame = key.roll((3, 5), (-2, -1)).expand(-1, -1, 18, -1, -1).clone()
        frame[:, :, :, 56:59, 65:70] += 1.25
        ref = frame.clone()
        pattern = locked.template
        motion, weight = pattern.locate(pattern.part(frame[:, :, 0]))
        torch.testing.assert_close(
            motion, torch.tensor([[5.0, 3.0]]), atol=0.15, rtol=0.0
        )
        self.assertGreater(float(weight[0, 0]), 0.95)
        _, out, active = locked.advance(frame, True, True)
        self.assertTrue(active)
        correction = out - frame
        self.assertLess(float(correction[:, :, :, 57, 67].mean()), -0.8)
        self.assertEqual(float(correction[:, :, :, :45].abs().max()), 0)
        self.assertTrue(torch.equal(ref, frame))
        mutated = frame.clone()
        mutated[:, :, 15:] = 0
        _, check, _ = locked.advance(mutated, True, True)
        self.assertTrue(torch.equal(out[:, :, :15], check[:, :, :15]))
        _, trial, _ = locked.advance(frame, True, True)
        self.assertTrue(torch.equal(out, trial))

    def test_listener_releases_and_skips_missing_or_offscreen_anchors(self):
        import torch

        from phase3.idle_match import Listener
        from phase3.quiet_history import WARM

        x = torch.zeros(1, 5, 17, 96, 128, dtype=torch.bfloat16)
        v = Listener("trigger", WARM - 1)
        v, _, _ = v.advance(x, True, True)
        with self.assertRaises(ValueError):
            v.advance(x, True, True)
        for point in [None, [4, 1, 30], [207, 258, 62]]:
            w = v.commit(None, lambda _, point=point: point)
            for clear in [False, True]:
                next_state, y, active = w.advance(x, True, clear)
                self.assertTrue(torch.equal(x, y))
                if not clear:
                    self.assertIsNone(next_state.template)
                    self.assertEqual(next_state.count, 0)
                    self.assertIs(y, x)
                if point is None or not clear:
                    self.assertFalse(active)
            next_state, y, active = w.advance(x, False, False)
            self.assertFalse(active)
            self.assertIsNone(next_state.template)
            self.assertIs(y, x)
        with self.assertRaises(ValueError):
            v.advance(x, False, True)

    def test_projection_uses_no_halo_or_next_speech(self):
        import torch

        from phase3.quiet_history import WARM
        from phase3.quiet_view import VIEWS, QuietView

        for arm in VIEWS:
            v = QuietView((208, 230, 86), arm)
            quiet = torch.zeros(1, 3, 18, 48, 64)
            quiet[:, :, [0, 17]] = 9
            loud = torch.ones_like(quiet)
            v, raw, applied = v.advance(loud, False, False)
            self.assertFalse(applied)
            self.assertIs(raw, loud)
            for _ in range(WARM):
                v, raw, applied = v.advance(quiet, True, True)
                self.assertFalse(applied)
                self.assertIs(raw, quiet)
            self.assertFalse(v.mean.any())
            old = v.mean.clone()
            nxt, result, applied = v.advance(loud, True, True)
            self.assertIs(nxt, v)
            self.assertTrue(applied)
            self.assertTrue(torch.equal(v.mean, old))
            self.assertTrue(torch.all(loud == 1))
            self.assertTrue(torch.all(result[:, :, :, :, :8] == 1))
            target = 18 if arm == "above" else 29
            self.assertLess(float(result[0, 0, 1, target, 26]), 0.85)
            other = 29 if arm == "above" else 18
            self.assertEqual(float(result[0, 0, 1, other, 26]), 1.0)
            shorter = loud[:, :, :17].clone()
            shorter[:, :, 15:] = -1.0
            _, changed, _ = v.advance(shorter, True, True)
            self.assertTrue(torch.equal(result[:, :, :15], changed[:, :, :15]))
            # Idle speculation decodes 32 slots and a halo. The second
            # half must never change any first-half observation or output.
            pair = torch.cat([loud, torch.zeros_like(loud[:, :, :15])], 2)
            _, changed, _ = v.advance(pair, True, True)
            self.assertTrue(torch.equal(result, changed[:, :, :18]))
            start = QuietView(v.point, arm)
            actual, _, _ = start.advance(pair, True, True)
            self.assertTrue(torch.equal(actual.mean, torch.ones_like(actual.mean)))
            for now in [True, False]:
                reset, released, active = v.advance(loud, now, False)
                self.assertFalse(active)
                self.assertIs(released, loud)
                self.assertIsNone(reset.mean)
            with self.assertRaises(ValueError):
                v.advance(loud, False, True)

    def test_projection_rejects_unseen_speech_and_opposite_direction(self):
        import torch

        from phase3.quiet_view import QuietView

        z = torch.zeros(1, 2, 17, 48, 64)
        v = QuietView((208, 230, 86), "project")
        for _ in range(10):
            v, raw, applied = v.advance(z, True, True)
            self.assertIs(raw, z)
            self.assertFalse(applied)
        v, _, _ = v.advance(z + 1, False, False)
        for _ in range(10):
            v, _, _ = v.advance(z, True, True)
        _, reverse, applied = v.advance(z - 1, True, True)
        self.assertTrue(applied)
        self.assertTrue(torch.equal(reverse, z - 1))
        with self.assertRaises(ValueError):
            v.advance(z[:, :, :16], True, True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class DisplayOverlap(unittest.TestCase):
    def test_only_the_held_ticks_are_joined_and_latents_remain_untouched(self):
        import torch

        from phase3.overlap import combine

        for width in (1, 2, 4, 8):
            torch.manual_seed(1)
            old = torch.randn(1, 3, width + 1, 4, 4)
            now = torch.randn(1, 3, 18 + width, 4, 4)
            prior = old.clone()
            output = combine(old, now, width)
            torch.testing.assert_close(output[:, :, :1], old[:, :, :1], rtol=0, atol=0)
            self.assertTrue(torch.equal(old, prior))
            self.assertTrue(
                (output >= torch.minimum(old, now[:, :, : width + 1])).all()
            )
            self.assertTrue(
                (output <= torch.maximum(old, now[:, :, : width + 1])).all()
            )
            now[:, :, width + 1 :] += 5
            self.assertTrue(torch.equal(output, combine(old, now, width)))
            with self.assertRaises(ValueError):
                combine(old[:, :, :-1], now, width)
            with self.assertRaises(ValueError):
                combine(old, now[:, :, :12], width)


class ConversionMatch(unittest.TestCase):
    def test_shared_pcm_is_source_bound_and_cannot_grow(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from phase2.matched import restore, save

        with TemporaryDirectory() as d:
            path = Path(d)
            values = [
                (b"abcd", np.empty(0, np.int16)),
                (b"efgh", np.arange(4, dtype=np.int16)),
            ]
            save(path, {"demo": values})
            trace = SimpleNamespace(chunks=[(0, b"abc"), (0.3, b"defghij")])
            received = restore(path, {"demo": trace})["demo"]
            self.assertEqual(received[0][1].size, 0)
            self.assertEqual(received[1][0], b"efgh")
            np.testing.assert_array_equal(received[1][1], values[1][1])
            with self.assertRaises(ValueError):
                received.append(values[0])
            for raw in [b"abceefgh", b"ab", b"abcdefghijkl"]:
                with self.assertRaises(ValueError):
                    restore(path, {"demo": SimpleNamespace(chunks=[(0, raw)])})
            with self.assertRaises(ValueError):
                save(path, {"../bad": values})


class QuietBranchTests(unittest.TestCase):
    def test_head_proxy_ignores_translation_uniform_scale_and_roll(self):
        from phase3.attentive import bearing

        a = np.array([[20, 5], [60, 5], [45, 17]])
        np.testing.assert_allclose(bearing(*a), [0.125, 0.3])
        b = 2 * a @ np.array([[0, 1], [-1, 0]]) + [77, 44]
        np.testing.assert_allclose(bearing(*b), bearing(*a))
        self.assertIsNone(bearing(a[0], a[0], a[2]))

    def test_alternate_visual_cue_uses_paired_keys_and_values_only(self):
        from phase3.attentive import BANDS, routes

        base = [object() for _ in range(384)]
        visual = [object() for _ in range(192)]
        for mode, rows in routes(base, visual).items():
            start, stop = BANDS[mode]
            for i, tensor in enumerate(rows):
                layer, slot = divmod(i, 8)
                expected = (
                    visual[layer * 4 + slot]
                    if slot < 4 and start <= layer < stop
                    else base[i]
                )
                self.assertIs(tensor, expected)
            rows.clear()
            self.assertEqual(len(base), 384)
            self.assertEqual(len(visual), 192)
        for a, b in [(base[1:], visual), (base, visual[:-1])]:
            with self.assertRaises(ValueError):
                routes(a, b)

    def test_stage_only_steering_selects_both_video_projections(self):
        from phase3.attentive import STAGES, routes

        base = [object() for _ in range(384)]
        visual = [object() for _ in range(192)]
        rows = routes(base, visual, STAGES)
        selected = {}
        for label, bank in rows.items():
            changed = {
                i for i, (a, b) in enumerate(zip(base, bank, strict=True)) if a is not b
            }
            self.assertEqual(len(changed), 64 if label == "attendMiddle" else 32)
            for index in changed:
                layer, slot = divmod(index, 8)
                self.assertIn(layer, range(*STAGES[label]))
                self.assertLess(slot, 4)
                self.assertIn(index ^ 2, changed)
                self.assertIs(bank[index], visual[4 * layer + slot])
            selected[label] = changed
        for a, b in (("midEarly", "midLate"), ("midLower", "midUpper")):
            self.assertEqual(selected[a] | selected[b], selected["attendMiddle"])
            self.assertFalse(selected[a] & selected[b])
        self.assertTrue(all(i % 2 == 0 for i in selected["midEarly"]))
        self.assertTrue(all(i % 2 == 1 for i in selected["midLate"]))
        self.assertEqual(routes(base, visual)["attendMiddle"], rows["attendMiddle"])

    @staticmethod
    def checkpoint():
        from dataclasses import make_dataclass

        cls = make_dataclass("Cursor", ["pcm", "state"], frozen=True)
        return cls([], (0, 0, None, None, ("ref", "audio"), ("last", "recent")))

    def test_cues_must_see_enough_quiet_before_changing(self):
        from phase3.quiet_history import WARM, QuietHistory

        original = self.checkpoint()
        x = np.zeros((23, 4), dtype=np.int16)
        start = QuietHistory()
        state = start
        for _ in range(WARM):
            state, branch, cue, changed = state.advance(
                x, original, original.state[4], "calm", {"calm"}
            )
            self.assertFalse(changed)
            self.assertIsNone(state.idle)
            self.assertEqual(branch.state, original.state)
            self.assertEqual(cue, "quiet")
        entered, new, cue, changed = state.advance(
            x, original, original.state[4], "calm", {"calm"}
        )
        self.assertTrue(changed)
        self.assertEqual(cue, "calm")
        self.assertEqual(entered.idle, "last")
        self.assertEqual(new.state, original.state)
        self.assertEqual(start.consecutive, 0)
        self.assertIsNone(state.idle)

        # A single sample at the limit of lookahead releases the cue,
        # without claiming it was in the committed 16 ticks.
        x[-1, -1] = 1
        next_state, _, cue, changed = entered.advance(
            x, original, original.state[4], "calm", {"calm"}
        )
        self.assertFalse(changed)
        self.assertEqual(cue, "quiet")
        self.assertEqual(next_state.consecutive, entered.consecutive + 1)
        self.assertIsNone(next_state.idle)
        x[15, 0] = -1
        next_state, *_ = entered.advance(
            x, original, original.state[4], "calm", {"calm"}
        )
        self.assertEqual(next_state, start)

    def test_wrong_history_and_pcm_must_fail(self):
        from phase3.quiet_history import QuietHistory

        p = self.checkpoint()
        q = QuietHistory()
        for x in [np.zeros((22, 4), np.int16), np.zeros((23, 4)), np.zeros(23)]:
            with self.assertRaises(ValueError):
                q.advance(x, p, p.state[4], "balance", {})
        with self.assertRaises(ValueError):
            q.advance(np.zeros((23, 2), np.int16), p, p.state[4], "unknown", {})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_anchor_only_changes_visual_sink_once_per_block(self):
        from dataclasses import replace

        import torch

        from phase3.quiet_history import WARM, QuietHistory

        x = np.zeros((23, 4), np.int16)
        s = self.checkpoint()
        sink = (torch.tensor([0.0, 0.0]), "quiet")
        prev = (torch.tensor([1.0, 2.0]), "past")
        original = replace(s, state=(*s.state[:4], sink, prev))
        q = QuietHistory(WARM)
        u, p, cue, active = q.advance(x, original, sink, "hold20", {})
        self.assertTrue(active)
        self.assertEqual(cue, "quiet")
        self.assertIs(p.state[5], prev)
        self.assertIs(p.state[4][1], sink[1])
        self.assertIs(original.state[4], sink)
        self.assertIs(u.idle, prev[0])
        self.assertTrue(torch.equal(p.state[4][0], torch.tensor([0.2, 0.4])))
        mid = replace(p, pcm=[0])
        x[0, 0] = 4
        v, z, _, active = u.advance(x, mid, sink, "hold20", {})
        self.assertIs(mid, z)
        self.assertFalse(active)
        self.assertIsNone(v.idle)
        _, w, _, active = v.advance(x, p, sink, "hold20", {})
        self.assertIs(w.state[4], sink)
        self.assertFalse(active)
        self.assertTrue(torch.equal(sink[0], torch.zeros(2)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class RegionQueries(unittest.TestCase):
    def test_stencils_support_prefix_suffix_and_noop(self):
        import torch

        from phase3.lip_attention import AREA, LipAudio, placement
        from phase3.locality import LocalAudio

        source = SimpleNamespace(device="cpu")
        head = LipAudio(source)
        shape = placement((208, 230, 86), "cpu")
        gen = torch.Generator().manual_seed(13)
        head.attach(shape)
        dense = LocalAudio(source)
        dense.select("localfull")
        key = (0, 8 * 4 + 2)
        for n in (2304, 768, 384):
            q, k, v, value = [
                torch.randn((1, m, 8), generator=gen) for m in (n, 96, 96, n)
            ]
            before = value.clone()
            head.select("lip0")
            self.assertTrue(torch.equal(head(key, q, k, v, 2, value), before))
            self.assertIs(head((0, key[1] + 1), q, k, v, 2, value), value)
            dense_y = dense(key, q, k, v, 2, value)
            selected = set()
            for arm in ("lipFull", "lipAbove"):
                head.select(arm)
                result = head(key, q, k, v, 2, value)
                rows = (result != before)[0].any(-1).nonzero().flatten()
                count = 9 * min(n // AREA, 4)
                expected = head.index[-count:] + n - 4 * AREA
                self.assertEqual(rows.tolist(), expected.tolist())
                self.assertTrue(selected.isdisjoint(rows.tolist()))
                selected = set(rows.tolist())
                w = head.weight[:, -count:]
                ref = before[:, rows] * (1.0 - w) + dense_y[:, rows] * w
                torch.testing.assert_close(result[:, rows], ref, atol=2e-6, rtol=1e-5)
                self.assertTrue(torch.equal(value, before))
            if n == 2304:
                self.assertTrue(torch.equal(result[:, :1536], before[:, :1536]))

    def test_landmark_and_checker_reject_wrong_patchifier(self):
        from phase3.lip_attention import LipAudio, placement

        for centre in [(0, 5, 30), (240, 90, 20), (260, 180, 0), (480, 350, 64)]:
            with self.assertRaises(ValueError):
                placement(centre, "cpu")

        def pipeline(fn):
            part = SimpleNamespace(video_patchifier=SimpleNamespace(patchify=fn))
            return SimpleNamespace(
                device="cpu", pipeline=SimpleNamespace(pipeline_components=part)
            )

        head = LipAudio(SimpleNamespace(device="cpu"))
        head.check_layout(pipeline(lambda z: z.reshape(1, -1, 1)))
        with self.assertRaises(ValueError):
            head.check_layout(pipeline(lambda z: z.transpose(2, 3).reshape(1, -1, 1)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class PreparedAudioTests(unittest.TestCase):
    def test_silence_requires_all_channels_and_full_history(self):
        import torch

        from phase3.prepared import Prepared, signature

        cache = Prepared.__new__(Prepared)
        cache.hits = cache.calls = cache.bypass = 0
        cache.encoder = object()
        cache.blank = torch.tensor([7])
        cache.run = lambda audio: torch.tensor([8])
        cache.encode = lambda audio, encoder: torch.tensor([9])
        wave = torch.zeros(1, 2, 71 * 1920)
        sample = SimpleNamespace(waveform=wave, sampling_rate=48000)
        cache.layout = signature(sample)
        cache.autocast = torch.get_autocast_dtype("cpu")
        result = cache(sample, cache.encoder)
        self.assertEqual(result.item(), 7)
        result.fill_(123)
        self.assertEqual(cache.blank.item(), 7)
        for t in [0, 32 * 1920, 48 * 1920, -1]:
            wave[0, 1, t] = 1 / 32768
            self.assertEqual(cache(sample, cache.encoder).item(), 8)
            wave.zero_()
        self.assertEqual(cache(sample, object()).item(), 9)
        for item in [
            SimpleNamespace(waveform=wave[:, :, :-1], sampling_rate=48000),
            SimpleNamespace(waveform=wave, sampling_rate=24000),
        ]:
            self.assertEqual(cache(item, cache.encoder).item(), 9)
        self.assertEqual(
            cache.counters(),
            {"audio_calls": 5, "silent_reuses": 1, "audio_bypassed": 3},
        )


class EdgeTests(unittest.TestCase):
    def test_choose_graph_by_committed_prefix(self):
        from phase3.support import segment

        for size in (768, 1200):
            for window in (8, 16):
                count = 32 // window
                # Restore in arbitrary order and revisit the same cursor.
                for i in (count - 1, 0, 1, count - 1):
                    self.assertEqual(segment(window, i * size // count, size), i)
                for length in (-1, 1, size, size + 1):
                    with self.assertRaises(ValueError):
                        segment(window, length, size)
        with self.assertRaises(ValueError):
            segment(16, 192, 768)

    def test_decay_respects_cost_and_endpoints(self):
        from phase3.padding import decay

        for width in (1, 3, 5, 12):
            for penalty in (0.25, 1, 3, 15):
                w = np.r_[decay(penalty, width), 0]
                self.assertEqual(w[0], 1)
                self.assertTrue(np.all(np.diff(w) < 0))
                np.testing.assert_allclose(
                    w[1:-1], penalty * np.diff(w, n=2), atol=2e-12
                )
        for args in ((-1, 5), (1, 14), (np.nan, 5)):
            with self.assertRaises(ValueError):
                decay(*args)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_prediction_reads_only_real_ticks(self):
        import torch

        from phase3.padding import predict

        x = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10, 1, 1)
        x[:, :, [0, -1]] = float("nan")
        self.assertEqual(predict(x, 8, "periodic", 1).item(), 1)
        self.assertEqual(predict(x, 4, "periodic", 1).item(), 5)
        self.assertEqual(predict(x, 1, "linear", 0.25).item(), 8.25)
        self.assertEqual(predict(x, 1, "average", 0.5).item(), 7.0)
        with self.assertRaises(ValueError):
            predict(x[:, :, :8], 8, "periodic", 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class PhotometryTests(unittest.TestCase):
    def test_guidance_is_local_timewise_and_preserves_opponent_direction(self):
        import torch

        from phase3.photometry import Guided

        shape = (1, 384, 512, 3)
        still = torch.randint(
            32,
            145,
            shape,
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(23),
        )
        frame = still + torch.tensor([9, 90, 10], dtype=torch.uint8)
        for slope in [False, True]:
            head = Guided(still, (256, 174, 96), slope=slope)
            y = head(torch.cat([still, frame]))
            self.assertTrue(torch.equal(still, y[:1]))
            self.assertTrue(torch.equal(head(frame), y[1:]))
            # At this extreme cast the +/-16 luma clamp is active. Removing
            # hue can increase channel MAE even while reducing the green cast.
            before = (frame.float() - still).mean((0, 1, 2))
            after = (y[1:].float() - still).mean((0, 1, 2))
            self.assertLess(
                after.max() - after.min(), (before.max() - before.min()) * 0.15
            )
            self.assertLess(after.square().mean(), before.square().mean())
            mild = still + torch.tensor([0, 48, 0], dtype=torch.uint8)
            self.assertLess(
                (head(mild).float() - still).abs().mean(),
                (mild.float() - still).abs().mean(),
            )
            delta = head.correction_maps(frame)
            t = delta - (delta * head.tint.luma_weights).sum(1, keepdim=True)
            self.assertLessEqual(t.abs().max(), 64.01)
            self.assertGreater(t.abs().max(), 20)

    def test_shared_measurement_and_bounded_changes(self):
        import torch

        from phase3.photometry import Bias, Joint, TintGuard

        rng = torch.Generator().manual_seed(308)
        region = (254, 167, 87)
        for h, w in ((384, 512), (480, 640)):
            still = torch.randint(
                24, 200, (1, h, w, 3), dtype=torch.uint8, generator=rng
            )
            light = Bias(still, region, spatial=True)
            cast = TintGuard(still)
            layer = Joint(still, region)
            x = torch.cat(
                [
                    still,
                    torch.roll(still, 8, 2) + 19,
                    still + torch.tensor([20, 4, 8], dtype=torch.uint8),
                ]
            )
            y = x.clone()
            expected = light.correction(x)[:, None] + cast.update(x)
            actual = layer.correction_maps(x)
            torch.testing.assert_close(
                actual, expected, atol=0 if w == 512 else 0.001, rtol=0
            )
            combined = layer(x)
            self.assertTrue(torch.equal(y, x))
            self.assertTrue(torch.equal(still, combined[:1]))
            self.assertTrue(torch.equal(combined[:2], layer(x[:2])))
            self.assertLessEqual((x.float() - combined).abs().max().item(), 52)
            with self.assertRaises(ValueError):
                layer(x.float())
            with self.assertRaises(ValueError):
                layer(x[:, 1:])

    def test_pooled_pairs_reject_duplicate_lookups(self):
        import torch

        from phase3.value_anchor import correspondence

        sink = torch.eye(3)
        recent = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.6, 0.5], [1.0, 0.0, 0.0]])
        i, m = correspondence(sink, recent)
        self.assertEqual(i.tolist(), [1, 1, 0])
        self.assertEqual(m.tolist(), [True, False, True])
        with self.assertRaises(ValueError):
            correspondence(sink, recent[:1])

    def test_reference_change_only_reads_history_never_writes_checkpoint(self):
        import torch

        from phase3.value_anchor import SPAN, ValueAnchor

        gen = torch.Generator().manual_seed(912)
        key = torch.randn(1, 3 * SPAN, 32, generator=gen)
        key[:, SPAN : 2 * SPAN].copy_(key[:, :SPAN])
        v = torch.randn(key.shape, generator=gen)
        before = v.clone()
        head = ValueAnchor("cpu")
        for name in ("balance", "staticV", "pairV", "smoothV"):
            head.select(name)
            for ticks in (SPAN, SPAN // 2):
                width = 2 * SPAN + ticks
                k = key[:, :width]
                sample = v[:, :width]
                result = head((0, 8), 2 * SPAN, k, sample)
                self.assertTrue(torch.equal(result, sample) == (name == "balance"))
                self.assertTrue(torch.equal(result[:, :SPAN], sample[:, :SPAN]))
                self.assertTrue(
                    torch.equal(result[:, 2 * SPAN :], sample[:, 2 * SPAN :])
                )
                delta = (result - sample)[:, SPAN : 2 * SPAN].reshape(4, 192, -1)
                self.assertLess((delta - delta[:1]).abs().max(), 1e-6)
                if name in ("pairV", "staticV"):
                    diff = (
                        (v[:, :SPAN] - v[:, SPAN : 2 * SPAN]).view(4, 192, -1).mean(0)
                    )
                    torch.testing.assert_close(delta[0], 0.25 * diff)
                self.assertIs(head((1, 8), 2 * SPAN, k, sample), sample)
                self.assertIs(head((0, 9), 2 * SPAN, k, sample), sample)
                self.assertIs(head((0, 8), SPAN, k, sample), sample)
                self.assertTrue(torch.equal(before, v))
        with self.assertRaises(ValueError):
            head.statistics()

    def test_stable_portrait_tint_is_exact_and_global_cast_has_bounded_strength(self):
        import torch

        from phase3.photometry import TintGuard

        start = torch.full((1, 384, 512, 3), 110, dtype=torch.uint8)
        for size in (5, 9):
            f = TintGuard(start, size=size)
            x = start.clone()
            x[:, :32, :32] = torch.tensor([90, 255, 145])
            self.assertTrue(torch.equal(f(x), x))
            x[:] = torch.tensor([80, 180, 90])
            delta = f.update(x)
            self.assertLessEqual(delta.abs().max(), 36.001)
            self.assertLess(delta[:, 1].mean(), -15.0)
            self.assertLess((delta * f.luma_weights).sum(1).abs().max(), 1e-4)
            self.assertTrue(torch.equal(f(start), start))
            self.assertTrue(torch.equal(f(x), f(torch.cat((x, start)))[:1]))
        with self.assertRaises(ValueError):
            TintGuard(start, size=4)

    def test_opponent_update_preserves_luminance_and_has_no_future_dependency(self):
        import torch

        from phase3.photometry import Bias, ColorMap

        gen = torch.Generator().manual_seed(490)
        for n in (8, 10):
            start = (
                torch.randint(60, 165, (1, 48, 64, 3), generator=gen, dtype=torch.uint8)
                .repeat_interleave(n, 1)
                .repeat_interleave(n, 2)
            )
            g = (228, 167, 91)
            full = ColorMap(start, g, reach=16)
            gray = Bias(start, g, spatial=True)
            self.assertTrue(torch.equal(full(start), start))
            drift = start.float() + torch.tensor([12.0, 49.0, -40.0])
            x = drift.repeat(2, 1, 1, 1)
            x[1] = 0
            control = gray.corrected(drift)
            y = full.corrected(x)
            self.assertTrue(torch.allclose(y[:1], full.corrected(drift), atol=1e-4))
            delta = y[:1] - control
            self.assertLess(delta.abs().max(), 16.01)
            self.assertLess(delta[..., 1].mean(), -1.0)
            self.assertLess(
                (delta @ torch.tensor([0.299, 0.587, 0.114])).abs().max(), 5e-5
            )
            self.assertLess(full.opponent(start.float() + 12).abs().max(), 0.001)
            with self.assertRaises(ValueError):
                ColorMap(start, g, reach=64)
            with self.assertRaises(ValueError):
                full(drift[:, 1:])

    def test_scaled_projection_does_not_move_colors_or_reuse_other_frames(self):
        import torch

        from phase3.photometry import Bias

        rng = torch.Generator().manual_seed(19)
        source = torch.randint(
            40, 200, (1, 48, 64, 3), dtype=torch.uint8, generator=rng
        )
        for n in (8, 10):
            ref = source.repeat_interleave(n, 1).repeat_interleave(n, 2)
            x = (ref + 9).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
            old = x.clone()
            for spatial in (False, True):
                measure = Bias(ref, (224, 167, 99), spatial=spatial)
                self.assertTrue(torch.equal(measure(ref), ref))
                result = measure.before_quantization(None, (), x)
                self.assertTrue(torch.equal(x, old))
                self.assertEqual(result.shape, x.shape)
                delta = (x - result) * 127.5
                self.assertTrue(torch.allclose(delta[:, 0], delta[:, 2], atol=5e-5))
                self.assertGreater(delta.mean(), 7.0)
                self.assertLess(delta.abs().max(), 16.0001)
                with self.assertRaises(ValueError):
                    measure(ref[:, :-1])

    def test_registration_does_not_move_or_relight_an_exact_reference(self):
        import torch

        from phase3.photometry import Register

        gen = torch.Generator().manual_seed(3)
        x = torch.randint(40, 200, (1, 48, 64, 3), generator=gen, dtype=torch.uint8)
        x = x.repeat_interleave(8, 1).repeat_interleave(8, 2)
        shifted = torch.roll(x, 8, 2) + 10
        blank = torch.full_like(x, 120)
        for use_robust in (False, True):
            measure = Register(x, (224, 167, 99), robust=use_robust)
            frames = measure(torch.cat([x, shifted, blank]))
            self.assertTrue(torch.equal(frames[:1], x))
            self.assertTrue(torch.equal(frames[2:], blank))
            self.assertEqual(
                int(frames[1, 167, 224, 0]), int(shifted[0, 167, 224, 0]) - 8
            )
            self.assertTrue(torch.equal(frames[1:2], measure(shifted)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class SyntheticTail(unittest.TestCase):
    def test_fit_matches_same_eight_ticks_before_input(self):
        import torch

        from phase3.repair import StartupOverlap

        obs = StartupOverlap()
        gen = torch.Generator().manual_seed(735)

        def fake(n):
            return torch.randn((1, 4, n, 5, 6), generator=gen)

        with self.assertRaises(ValueError):
            obs.fit()
        obs.hook(None, (fake(25),), fake(25))
        x = fake(57)
        z = fake(57)
        obs.hook(None, (x,), z)
        y = fake(57)
        # No error on the actual overlap, random pixels elsewhere.
        y[:, :, 17:25] = z[:, :, 49:57]
        obs.hook(None, (fake(57),), y)
        w = obs.fit()
        for weight in w.weights.values():
            self.assertEqual(torch.count_nonzero(weight).item(), 0)
        self.assertIsNone(obs.hidden)
        with self.assertRaises(ValueError):
            obs.fit()
        with self.assertRaises(ValueError):
            obs.hook(None, (x,), y)

    def test_calibrate_no_eval_data_and_no_rng_consumption(self):
        from unittest.mock import patch

        import torch

        from phase3 import repair

        class Toy(torch.nn.Module):
            causal = timestep_conditioning = False

            def __init__(self):
                super().__init__()
                self.conv_out = torch.nn.AvgPool3d((3, 1, 1), stride=1)

            def forward(self, z, *, generator):
                x = z[:, :2, :, :2, :3].repeat_interleave(8, 2)[:, :, 7:].float()
                return self.conv_out(torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2))

        decoder = Toy()
        seed = torch.random.get_rng_state().clone()
        x = next(repair.fields())
        with patch.object(repair, "fields", return_value=[x]):
            head = repair.calibrate(decoder, torch.bfloat16, "cpu")
        self.assertTrue(torch.equal(seed, torch.random.get_rng_state()))
        self.assertFalse(decoder.conv_out._forward_hooks)
        self.assertEqual(tuple(head.weights["context"].shape), (8, 6, 2))
        self.assertTrue(head.weights["context"].isfinite().all())

    def test_projection_reads_only_current_and_previous_ticks(self):
        import torch

        from phase3.repair import Tail, predictors

        x = torch.arange(34.0).reshape(1, 2, 17, 1, 1)
        y = x.clone()
        # Change the final tick without touching the other seven.
        y[:, :, -1] += 7
        self.assertTrue(
            torch.equal(predictors(x, "context")[:-1], predictors(y, "context")[:-1])
        )
        weights = torch.ones(8, 4, 3)
        hook = Tail({"deltas": weights}).hook("deltas")
        raw = torch.zeros(1, 3, 17, 1, 1)
        out = hook(None, (x,), raw)
        self.assertEqual(int(out[:, :, :9].count_nonzero()), 0)
        self.assertTrue(
            torch.allclose(out[:, :, 9:], torch.full_like(out[:, :, 9:], 16 / 255))
        )
        with self.assertRaises(ValueError):
            hook(None, (x,), raw[:, :, :16])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class UnadaptedProjections(unittest.TestCase):
    def design(self):
        import torch

        def route():
            return SimpleNamespace(to_v=torch.nn.Identity(), to_k=torch.nn.Identity())

        blocks = [
            SimpleNamespace(attn1=route(), video_to_audio_attn=route())
            for _ in range(48)
        ]
        for layer in (0, 24, 47):
            blocks[layer].attn1.to_v.register_forward_hook(lambda m, a, b: b)
        return SimpleNamespace(transformer_blocks=blocks)

    def test_only_plain_sites_reuse_irrevocable_values(self):
        import torch

        from phase3.selective import HistoryReuse

        x = torch.arange(18).reshape(1, 6, 3)
        new = 99 + x[:, -2:]
        model = self.design()
        for mode, size in (("plain", 45), ("mixed", 141)):
            store = HistoryReuse(model, mode)
            self.assertEqual(len(store.slots), size)
            cache = SimpleNamespace(video_bank={})
            for key in sorted(store.slots):
                raw = x + 1000 * key[0]
                store.attend(cache, key, 4, x, raw, raw + 1)
            x0 = x.clone()
            x.fill_(-1)
            for step in (0, 1):
                for layer in (0, 1, 24, 47):
                    for path in range(4):
                        index = 4 * layer + path
                        q, k, v = store.attend(cache, (step, index), 4, x, new, new + 1)
                        self.assertIs(q, x)
                        if (layer == 1 and path == 0) or (
                            mode == "mixed" and path == 3
                        ):
                            self.assertTrue(torch.equal(k[:, 4:], new))
                            expect = x0[:, :4] + (1000 * step if path == 3 else 0)
                            self.assertTrue(torch.equal(k[:, :4], expect))
                            self.assertTrue(torch.equal(v, k + 1))
                        else:
                            self.assertIs(k, new)
            x = x0

    def test_single_allocation_splice_matches_rejoin_and_cannot_write_a_branch(self):
        import torch

        from phase3.selective import HistoryReuse

        reuse = HistoryReuse(self.design(), "single")
        cache = SimpleNamespace(video_bank={})
        key = (0, 4)
        older = torch.arange(3 * 24).reshape(1, 24, 3)
        reuse.attend(cache, key, 16, None, older, older + 1)
        prefix = (older[:, 16:], older[:, 16:] + 1)
        values = 2 * older + 1
        for n in (2, 4):
            for length in range(n, 8, n):
                for step in (0, 1):
                    branch = (step, key[1])
                    now = values[:, :n] + step
                    mid = tuple(x[:, :length] + 10 * step for x in prefix)
                    _, k, v = reuse.attend(cache, branch, 16, None, now, now + 1)
                    parts = reuse.splice(cache, branch, 16, n, now, now + 1, mid)
                    for part, x, earlier in zip(parts, (k, v), mid, strict=True):
                        self.assertTrue(
                            torch.equal(
                                part, torch.cat((x[:, :16], earlier, x[:, 16:]), 1)
                            )
                        )
                        part.zero_()
                    self.assertTrue(
                        torch.equal(cache.video_bank[key][0], older[:, :16])
                    )
                    self.assertTrue(
                        torch.equal(mid[0], prefix[0][:, :length] + 10 * step)
                    )
        self.assertIsNone(reuse.splice(cache, (0, 0), 16, n, now, now + 1, mid))
        self.assertIsNone(
            reuse.splice(SimpleNamespace(), key, 16, n, now, now + 1, mid)
        )
        with self.assertRaises(ValueError):
            reuse.splice(cache, key, 16, n, now, now + 1, (mid[0], mid[1][:, :0]))

    def test_refuse_unpinned_projections_and_incomplete_bank(self):
        from phase3.selective import HistoryReuse

        model = self.design()
        reuse = HistoryReuse(model, "plain")
        with self.assertRaises(ValueError):
            reuse.finish(SimpleNamespace(video_bank={}), 0)
        model.transformer_blocks[12].attn1.to_k.register_forward_hook(lambda m, a, b: b)
        with self.assertRaises(ValueError):
            HistoryReuse(model, "plain")


class ShapeTests(unittest.TestCase):
    def test_proportions_ignore_scale_rotation_and_offset(self):
        from phase3.score_shape import proportions

        p = np.random.default_rng(14).normal(size=(400, 2)) * 24
        rotated = p @ np.array([[0.0, 1.0], [-1.0, 0.0]]) * 2 + 20
        np.testing.assert_allclose(proportions(p), proportions(rotated))

    def test_direct_error_exposes_wrong_timing(self):
        from phase3.score_shape import measures

        y = np.random.default_rng(615).uniform(0.02, 0.23, (94, 4))
        row = {"pause": [0.8, 2.2], "offset": 62}
        for delay in (-4, 0, 3):
            r = measures(np.roll(y, delay, 0), y, row)
            self.assertEqual(r["lag_ms"], 40 * delay)
            self.assertAlmostEqual(r["peak"], 1)
            self.assertEqual(r["center"] > 0, delay != 0)
        self.assertNotIn("lag_ms", measures(np.zeros_like(y), y, row))
        lost = y.copy()
        lost[57, 0] = np.nan
        self.assertEqual(measures(lost, y, row)["missing"], 1)
        self.assertNotIn("zero", measures(lost, y, row))
        with self.assertRaises(ValueError):
            measures(lost[:80], y, row)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
class PixelActivation(unittest.TestCase):
    def test_verify_once_and_fall_back_per_layout(self):
        from collections import Counter
        from unittest.mock import patch

        import torch

        from phase3.pixels import PixelFusion

        x = torch.arange(64, dtype=torch.float32).reshape(1, 64, 1, 1, 1)
        norm = SimpleNamespace(dim=1, eps=1e-6, forward=lambda v: v + 1)
        fusion = PixelFusion.__new__(PixelFusion)
        fusion.checks, fusion.counts = {}, Counter()
        f = fusion.fused(norm, lambda v: v + 2)
        fusion.evaluate = lambda v, eps: (v + 3).bfloat16()
        self.assertTrue(torch.equal(f(x), x + 3))
        with patch("phase3.pixels.supports", return_value=True):
            self.assertEqual(f(x).dtype, torch.bfloat16)
            other = x.expand(-1, -1, -1, -1, 8)
            fusion.evaluate = lambda v, eps: torch.zeros_like(v).bfloat16()
            self.assertTrue(torch.equal(f(other), other + 3))
            fusion.evaluate = lambda *args: self.fail("Rejected layout was reused")
            self.assertTrue(torch.equal(f(other), other + 3))
        self.assertEqual(fusion.counts, {"fused": 1, "unsupported": 1, "fallback": 2})


class WorkspaceProof(unittest.TestCase):
    def test_restore_another_saved_midpoint_invalidates_the_old_one(self):
        import weakref

        from phase3.workspace import Workspace

        class Record:
            pass

        cache = Record()
        ref = weakref.ref(cache)
        prefix = {0: (Record(), Record()), 1: (Record(), Record())}
        w = Workspace()
        self.assertFalse(w.acquire(cache, prefix))
        w.record(cache, prefix)
        self.assertTrue(w.acquire(cache, prefix))
        self.assertFalse(w.acquire(cache, {**prefix, 1: (Record(), prefix[1][1])}))
        self.assertFalse(w.acquire(cache, prefix))
        w.record(cache, prefix)
        self.assertFalse(w.acquire(Record(), prefix))
        w.record(cache, prefix)
        del cache
        self.assertIsNone(ref())
        self.assertFalse(w.acquire(Record(), prefix))
        with self.assertRaises(ValueError):
            w.record(Record(), {})


class TimingEnvelope(unittest.TestCase):
    def test_forecast_reserves_next_first_half(self):
        from phase3.deadline import Estimate

        estimate = Estimate(cushion=0.43)
        self.assertAlmostEqual(estimate(25, 0.4, 0.14, 1, True, 0), 0.54)
        self.assertAlmostEqual(estimate(57, 0.4, 0.14, 1, False, 0), 0.61)
        self.assertAlmostEqual(estimate(73, 0.4, 0.14, 1, False, 0), 0.48)
        self.assertAlmostEqual(estimate(73, 0.4, 0.3, 0.6, True, 8), 0.84)
        self.assertAlmostEqual(estimate(73, 0.61, 0.3, 0.6, True, 8), 0.94)

    def test_old_batched_and_stalled_receipts_fall_back(self):
        from phase3.deadline import ReceiptGate

        g = ReceiptGate()
        for i in range(1, 16):
            g.observe(i, i / 25)
        self.assertFalse(g.stable(0.60))
        g.observe(16, 0.64)
        self.assertTrue(g.stable(0.65))
        self.assertFalse(g.stable(0.73))
        g.observe(19, 0.66)
        self.assertFalse(g.stable(0.66))
        for i in range(20, 36):
            g.observe(i, 0.66 + (i - 19) / 25)
        self.assertTrue(g.stable(1.31))
        g.observe(35, 1.31, underrun=True)
        self.assertFalse(g.stable(1.31))

    def test_profile_is_opt_in(self):
        from phase3.deadline import configure

        r = SimpleNamespace(look=0, allow_replacement=True)
        configure("carry7", r)
        self.assertFalse(hasattr(r, "forecast"))
        with self.assertRaises(ValueError):
            configure("recent7", r)
        r.look = 7
        configure("recent7", r)
        self.assertEqual(r.max_listen, 8)
        self.assertFalse(r.receipt_gate.stable(0))


class CrossClock(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(24, dtype=float).reshape(1, 1, 12, 2) / 25
        self.modality = SimpleNamespace(positions=self.x.copy())
        self.simple = SimpleNamespace(
            _prepare_positional_embeddings=lambda **kw: kw["positions"]
        )
        self.pre = SimpleNamespace(
            simple_preprocessor=self.simple,
            audio_cross_attention_dim=512,
            cross_pe_max_pos=20,
            prepare=self.prepare,
        )
        self.model = SimpleNamespace(audio_args_preprocessor=self.pre)

    def prepare(self, modality, cross_modality=None):
        embed = self.simple._prepare_positional_embeddings
        own = embed(positions=modality.positions)
        if cross_modality is None:
            return own
        return own, embed(
            positions=modality.positions[:, :1],
            max_pos=[20],
            inner_dim=512,
            use_middle_indices_grid=True,
        )

    def test_quiet_intervals_require_upcoming_voice_and_no_current_speech(self):
        from phase3.phaseclock import quiet_groups

        packet = np.zeros((23, 1920), np.int16)
        self.assertEqual(quiet_groups(packet), (False, False))
        packet[12] = 1024
        self.assertEqual(quiet_groups(packet), (True, False))
        packet[7] = -256
        self.assertEqual(quiet_groups(packet), (False, False))
        packet[12] = 0
        packet[22] = -32768
        self.assertEqual(quiet_groups(packet), (False, True))
        with self.assertRaises(ValueError):
            quiet_groups(packet[:22])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
    def test_delay_locality_in_each_half(self):
        import torch

        from phase3.phaseclock import delay_quiet

        x = torch.arange(12, dtype=torch.float32).repeat_interleave(192)
        x = torch.stack([x, x + 0.32], dim=-1)[None, None]
        for start in (0, 16):
            y = delay_quiet(x, start, (False, True), 4)
            active = torch.zeros_like(x)
            i = 9 + start // 8
            active[:, :, i * 192 : (i + 1) * 192] = 0.16
            torch.testing.assert_close(x - y, active)
            self.assertIs(x, delay_quiet(x, start, (True, True), 0))
        with self.assertRaises(ValueError):
            delay_quiet(x[:, :, 1:], 0, (True, False), 4)

    def test_changes_only_cross_positions(self):
        from phase3.phaseclock import TICKS, clock

        for ticks in TICKS.values():
            with clock(self.model, ticks):
                self.assertIs(self.pre.prepare(self.modality), self.modality.positions)
                own, other = self.pre.prepare(self.modality, object())
                np.testing.assert_array_equal(own, self.x)
                np.testing.assert_allclose(other, self.x + ticks / 25)
            _, raw = self.pre.prepare(self.modality, object())
            np.testing.assert_array_equal(raw, self.x)

    def test_fails_closed_and_restores_on_signature_change(self):
        from phase3.phaseclock import clock

        old = self.simple._prepare_positional_embeddings
        self.pre.cross_pe_max_pos = 30
        with (
            self.assertRaisesRegex(ValueError, "Unexpected audio"),
            clock(self.model, 2),
        ):
            self.pre.prepare(self.modality, object())
        self.assertIs(self.simple._prepare_positional_embeddings, old)
        self.assertEqual(self.pre.prepare, self.prepare)
        with self.assertRaisesRegex(ValueError, "bypassed"), clock(self.model, 2):
            pass


class DecoderSupport(unittest.TestCase):
    def test_only_withhold_future_audio_during_exact_silence(self):
        from phase3.lead import limit_lookahead

        x = np.zeros(23 * 4, dtype=np.int16)
        x[18 * 4 :] = 71
        before = x.copy()
        limited = limit_lookahead(x, 16, 2, 4)
        self.assertFalse(limited.any())
        np.testing.assert_array_equal(x, before)
        # The first 2 future ticks are silent. A cap of 4 must preserve
        # the next 2 voiced ticks and exclude only ticks 20 through 22.
        partial = limit_lookahead(x, 16, 4, 4)
        np.testing.assert_array_equal(partial[: 20 * 4], before[: 20 * 4])
        self.assertFalse(partial[20 * 4 :].any())
        self.assertIs(limit_lookahead(x, 16, 7, 4), x)
        np.testing.assert_array_equal(x, before)
        x[16 * 4 - 1] = -1
        self.assertIs(limit_lookahead(x, 16, 0, 4), x)
        with self.assertRaises(ValueError):
            limit_lookahead(x, 16, 8, 4)

    def check_layout(self, length, layers, ranges):
        original = np.random.default_rng(1403).normal(size=length)
        joint = original
        for op in layers:
            joint = toy(joint, *op)
        for lo, hi in ranges:
            with self.subTest(lo=lo, hi=hi):
                use, crops = support(length, layers, lo, hi)
                x = original[use]
                for crop, op in zip(crops, layers, strict=True):
                    self.assertEqual(len(x), crop.before)
                    x = toy(x, *op)
                    self.assertEqual(len(x), crop.after)
                    x = x[crop.keep]
                np.testing.assert_array_equal(x, joint[lo:hi])

    def test_symmetric_halo_keeps_native_phase(self):
        layers = [(1, 1)]
        for depth, stride in ((2, 2), (2, 2), (4, 2), (6, 1), (4, 1)):
            layers += [(2, 1)] * depth + [(1, stride)]
        self.check_layout(
            8, layers, [(25, 41), (41, 57), (25, 57), (0, 57), (0, 1), (56, 57)]
        )
        for lo, hi in [(25, 41), (41, 57)]:
            used, crops = support(8, layers, lo, hi)
            self.assertEqual(used, slice(0, 8))
            self.assertEqual(crops[-1].before, 17 + int(hi < 57))
            self.assertLess(crops[-3].before, 30)

    def test_all_output_offsets(self):
        layers = [(1, 2), (2, 1), (1, 2), (1, 1)]
        self.check_layout(
            8, layers, [(i, j) for i in range(29) for j in range(i + 1, 30)]
        )

    def test_no_unrepresentable_requests(self):
        for request in [(0, 0), (-1, 2), (15, 16), (5, 4)]:
            with self.assertRaises(ValueError):
                support(8, [(1, 2)], *request)
        with self.assertRaises(ValueError):
            support(8, [(1, 3)], 1, 4)

    def test_bridge_minimizes_discrete_acceleration(self):
        for k in range(1, 13):
            w = curve(k)
            self.assertEqual(w[0], 1)
            self.assertGreater(w[-1], 0)
            self.assertTrue(np.all(np.diff(w) < 0))
            # A minimum on the free entries has zero first derivative
            # under the quadratic penalty on second differences.
            t = np.r_[1, w, 0, 0]
            np.testing.assert_allclose(np.diff(t, 4), 0, atol=1e-11)
        for n in [0, 13]:
            with self.assertRaises(ValueError):
                curve(n)


class DetailLayer(unittest.TestCase):
    def test_temporal_residual_is_causal_and_preserves_joint_changes(self):
        from phase3.detail import difference, linear, project

        a = np.full((16, 24), 88, np.float32)
        b = project(a, linear())
        np.testing.assert_allclose(b, 88, atol=1e-5)
        old = (b + 5, b)
        new = (b + 9, b + 4)
        for weight in (0.25, 0.5):
            np.testing.assert_allclose(difference(new, None, weight), new[0])
            np.testing.assert_allclose(difference(new, old, weight), new[0])
            moved = difference((b + 6, b), old, weight)
            self.assertTrue((moved < b + 6).all() and (moved > b + 5).all())

    @staticmethod
    def filters():
        from phase3.detail import fit

        rng = np.random.default_rng(1107)
        return fit([(rng.normal(size=(40, 48)), rng.normal(size=(50, 60)))])

    def test_filter_constraints_and_coordinate_system(self):
        from phase3.detail import cubic, fit, project

        base = cubic()
        w = self.filters()
        self.assertGreater(np.abs(w - base).max(), 1e-4)
        self.assertLessEqual(np.abs(w - base).sum(1).max(), 0.55001)
        np.testing.assert_allclose(w.sum(1), 1, atol=1.0e-6)
        yy, xx = np.indices((36, 48))
        ramp = 51 + 0.75 * xx + yy
        inside = np.s_[5:-5, 5:-5]
        np.testing.assert_allclose(
            project(ramp, base)[inside], project(ramp, w)[inside], atol=0.0002
        )
        random = np.random.default_rng(93).uniform(0, 255, size=ramp.shape)
        np.testing.assert_allclose(
            project(random, w).T, project(random.T, w), atol=0.0002
        )
        np.testing.assert_allclose(
            project(random, w)[:, ::-1], project(random[:, ::-1], w), atol=0.0002
        )
        with self.assertRaises(ValueError):
            fit([(np.zeros((40, 40)), np.zeros((51, 50)))])
        with self.assertRaises(ValueError):
            fit([(np.zeros((40, 40)), np.full((50, 50), np.nan))])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ColorDirections(unittest.TestCase):
    def test_exposure_preserved_and_inverse_recovers_chroma(self):
        import torch

        from phase3 import color_axis as a

        synthetic = np.zeros((128, 3))
        synthetic[:3] = 40 * np.eye(3)
        w, s = a.inverse([synthetic, synthetic])
        np.testing.assert_allclose(s, 40)
        z = torch.zeros((1, 128, 4, 12, 16))
        for variant in ("green", "blue", "side", "split"):
            g = a.target(variant, "cpu")
            np.testing.assert_allclose(
                np.einsum("c,bcij->bij", a.LUMA, g.numpy()), 0, atol=2e-6
            )
            corrected = a.mix(z, g, torch.from_numpy(w))
            np.testing.assert_allclose(
                (corrected[0, :3, 0] * 40).numpy(),
                g[0].numpy() / (1 + a.RIDGE),
                atol=1e-6,
            )
            self.assertEqual(float(z.abs().max()), 0)

    def test_cap_bounds_and_bad_inputs(self):
        import torch

        from phase3 import color_axis as a

        with self.assertRaises(ValueError):
            a.inverse([np.ones((128, 3))])
        z = torch.randn((1, 128, 4, 12, 16))
        w = torch.ones((128, 3))
        rgb = a.target("luma", "cpu")
        delta = a.mix(z, rgb, w, max_rms=0.08) - z
        self.assertLessEqual(float(delta.abs().max()), 0.08001)
        with self.assertRaises(ValueError):
            a.mix(z[:, :, :2], rgb, w)
        with self.assertRaises(ValueError):
            a.mix(z, rgb, w, max_rms=10)
        with self.assertRaises(ValueError):
            a.feedback(z, torch.zeros((32, 384, 512, 3)), None, w, 0.1)

    def test_reused_tint_is_the_original_field_and_survives_no_packet(self):
        import torch

        from phase3 import color_axis as a
        from phase3.photometry import Joint

        rng = torch.Generator().manual_seed(855)
        still = torch.randint(
            50, 180, (1, 384, 512, 3), dtype=torch.uint8, generator=rng
        )
        seq = still.expand(16, -1, -1, -1).clone()
        seq[:, :, :, 1].add_(16)
        layer = Joint(still, (256, 140, 60))
        w = torch.randn((128, 3), generator=rng)
        z = torch.randn((1, 128, 4, 12, 16), dtype=torch.bfloat16, generator=rng)
        result = layer(seq)
        previous = a.feedback(z, seq, layer.tint, w, 0.21)
        self.assertGreater(float(previous[1].abs().max()), 0)
        layer.tint = a.SharedTint(layer.tint)
        self.assertTrue(torch.equal(result, layer(seq)))
        with self.assertRaises(RuntimeError):
            layer(seq)
        field = layer.tint.take()
        current = a.from_maps(z, field, w, 0.21)
        for x, y in zip(previous, current, strict=True):
            self.assertTrue(torch.equal(x, y))
        with self.assertRaises(RuntimeError):
            layer.tint.take()
        with self.assertRaises(ValueError):
            a.from_maps(z, field[:8], w, 0.21)

    def test_unchanged_output_is_inert(self):
        import torch

        from phase3 import color_axis as a
        from phase3.photometry import TintGuard

        w = torch.randn((128, 3))
        z = torch.randn((1, 128, 4, 12, 16), dtype=torch.bfloat16)
        frame = torch.full((1, 384, 512, 3), 111, dtype=torch.uint8)
        revised, offset = a.feedback(
            z, frame.expand(16, -1, -1, -1), TintGuard(frame), w, 0.2
        )
        self.assertTrue(torch.equal(z, revised))
        self.assertEqual(float(offset.abs().max()), 0)


class PacketOffers(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import json
        from dataclasses import make_dataclass

        from phase3.stitch import Offer, Opportunistic

        self.events = []
        Container = make_dataclass(
            "Container", ["audio", "frames", "overlap"], frozen=True
        )
        Item = make_dataclass(
            "Item",
            ["batch", "response_start", "speech_samples", "speech_offset"],
            frozen=True,
        )
        Packet = make_dataclass("Packet", ["end", "item"], frozen=True)
        n = 1920 * 16

        def packet(i):
            a = SimpleNamespace(
                sample_start=n * i, epoch=2, response_id="r", valid_samples=n
            )
            data = Container(
                a,
                np.zeros((16, 4, 6, 3), np.uint8),
                None
                if not i
                else Offer(
                    self.p.end,
                    np.ones((8, 4, 6, 3), np.uint8),
                    np.full((6, 4, 6, 3), 2, np.uint8),
                ),
            )
            return Packet(
                SimpleNamespace(position=n * (i + 1)), Item(data, n * i, n, 0)
            )

        self.p = packet(0)
        self.q = packet(1)
        header = json.dumps(
            {
                "audioSize": 4,
                "start": 0,
                "epoch": 2,
                "response": 0,
                "speechSamples": n,
                "speechOffset": 0,
            }
        ).encode()
        self.base = len(header).to_bytes(4, "big") + header + b"abcdold"
        self.codec = object()
        self.previous = (object(), self.codec)
        self.seen = []

        def encode(item, prev, h264, mode):
            self.seen.append(prev)
            return self.base[:-3] + b"newer", "updated-state"

        self.r = SimpleNamespace(
            queue=[self.p, self.q],
            worker=SimpleNamespace(
                buffer=SimpleNamespace(epoch=2),
                mode="stream7",
                h264=True,
                encode=encode,
            ),
            _log=lambda event, **meta: self.events.append(event),
        )
        self.lane = Opportunistic()

    async def complete(self):
        self.lane.offer(self.r, self.p, self.previous)
        self.lane.offer(self.r, self.p, self.previous)
        await self.lane.pending[2]
        self.assertEqual(self.seen, [(self.previous[0], None)])

    async def test_ready_join_changes_exactly_two_unsent_intervals(self):
        await self.complete()
        item, new, state, _ = self.lane.choose(self.r, self.p, self.base)
        self.assertEqual(state, "updated-state")
        self.assertEqual(new, self.base[:-3] + b"newer")
        self.assertEqual(self.events, ["join_offered", "join_selected"])
        self.assertIs(self.r.queue[1].end, self.q.end)
        self.assertIs(item.batch.audio, self.p.item.batch.audio)
        self.assertIs(self.r.queue[1].item.batch.audio, self.q.item.batch.audio)
        self.assertFalse(
            self.p.item.batch.frames.any() or self.q.item.batch.frames.any()
        )
        self.assertEqual(item.batch.frames[:, 0, 0, 0].tolist(), [0] * 8 + [1] * 8)
        self.assertEqual(
            self.r.queue[1].item.batch.frames[:, 0, 0, 0].tolist(), [2] * 6 + [0] * 10
        )

    async def test_late_and_replaced_packets_never_block_or_apply(self):
        from dataclasses import replace

        self.lane.offer(self.r, self.p, self.previous)
        self.assertIsNone(self.lane.choose(self.r, self.p, self.base))
        await self.lane.pending[2]
        self.r.queue[1] = replace(self.q)
        self.assertIsNone(self.lane.choose(self.r, self.p, self.base))
        self.assertEqual(self.events, ["join_offered", "join_expired", "join_stale"])
        self.assertFalse(self.r.queue[1].item.batch.frames.any())

    async def test_refuse_changed_audio(self):
        await self.complete()
        with self.assertRaises(ValueError):
            self.lane.choose(self.r, self.p, self.base[:-7] + b"abcd".upper() + b"old")
        self.assertIs(self.r.queue[1], self.q)

    async def test_abandoned_epoch_and_edge_tokens_are_rejected(self):
        from dataclasses import replace

        from phase3.stitch import accepts

        self.assertFalse(
            accepts(
                replace(self.p, end=SimpleNamespace(position=self.p.end.position)),
                self.q,
                2,
            )
        )
        self.assertFalse(
            accepts(
                replace(self.p, item=replace(self.p.item, speech_samples=0)), self.q, 2
            )
        )
        self.assertFalse(
            accepts(
                self.p, replace(self.q, item=replace(self.q.item, speech_offset=1)), 2
            )
        )
        self.q.item.batch.audio.response_id = "different"
        self.assertFalse(accepts(self.p, self.q, 2))
        self.q.item.batch.audio.response_id = "r"
        await self.complete()
        self.r.worker.buffer.epoch = 3
        self.assertIsNone(self.lane.choose(self.r, self.p, self.base))
        self.assertEqual(self.events, ["join_offered", "join_stale"])
        self.assertIs(self.r.queue[1], self.q)


class PacedSession(unittest.TestCase):
    def test_schedule_repeats_source_timing_but_varies_the_stops(self):
        from phase3 import program as p

        raw = [np.full(160 * p.FS, k, dtype=np.int16) for k in range(1, 5)]
        x, plan = p.schedule(raw)
        self.assertEqual(
            p.signature(x),
            "217bc3fd7cd7b7719232bfda36297819e44856962c7a9770d7e581164975a018",
        )
        self.assertEqual((len(plan), sum(r["short"] for r in plan)), (75, 15))
        self.assertEqual(sum(map(p.collect, range(p.BLOCKS))), 36)
        self.assertEqual(int(p.keep(0, p.FRAMES).sum()), 14408)
        x[p.PAUSES[0][0] * p.FS * 32] = 1
        with self.assertRaises(ValueError):
            p.signature(x)
        with self.assertRaises(ValueError):
            p.schedule(raw[:3])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_missing_packet_and_thinning_restart_are_detected(self):
        import pandas as pd

        from phase3 import program as p
        from phase3.long_clock import clock

        ticks = np.arange(0, p.FRAMES, 16)
        table = pd.DataFrame(
            {
                "tick": ticks,
                "mode": "quiet",
                "key": "call07",
                "bytes": 1024,
                "start": 0.1,
                "ms": 500.0,
                "encode": 1.9,
                "send": 502.1,
                "decode": 5.0,
                "ready": 507.1,
                "allocated": 100,
                "changed": 0,
                "visible": p.keep(0, p.FRAMES).reshape(-1, 16).sum(1),
                "free_group": ticks % 64 == 48,
            }
        )
        self.assertEqual(clock(table)["frames"], 14408)
        table.loc[1, ["start", "send", "ready"]] += 210
        self.assertEqual(clock(table)["late"], 1)
        for bad in (
            table.iloc[:-1],
            table.assign(tick=0),
            table.assign(visible=15),
            table.assign(ready=10),
            table.assign(send=np.nan),
            table.assign(free_group=True),
        ):
            with self.assertRaises(ValueError):
                clock(bad)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ConditionalDecoder(unittest.TestCase):
    def test_local_prediction_can_only_change_fine_luminance(self):
        import torch

        from phase3 import surface

        generator = torch.Generator().manual_seed(312)

        def rand(*s):
            return torch.rand(*s, generator=generator)

        src = rand(1, 3, 1, 48, 64) - 0.5
        feat = rand(1, 128, 1, 12, 16)
        readout = surface.Readout.fit(src, src + 0.04 * (rand(*src.shape) - 0.5), feat)
        identity = surface.Readout.fit(src, src, feat)
        self.assertEqual(tuple(readout.response.shape), (128, 16))
        x = rand(1, 3, 3, 48, 64) - 0.5
        features = rand(1, 128, 3, 12, 16)
        before = features.clone()
        for name in (*surface.METHODS, *surface.PRESERVE):
            y = readout.apply(name, x, features)
            cut = readout.apply(name, x[:, :, :2], features[:, :, :2])
            self.assertTrue(torch.allclose(y[:, :, :2], cut, atol=1e-5))
            residual = (y - x) * 127.5
            self.assertLessEqual(float(residual.abs().max()), 5.001)
            self.assertTrue(torch.allclose(residual[:, 0], residual[:, 2], atol=1e-5))
            if name != "sharp":
                self.assertTrue(torch.equal(identity.apply(name, x, features), x))
        self.assertTrue(torch.equal(before, features))
        with self.assertRaises(ValueError):
            readout.apply("feature", x, feat)
        with self.assertRaises(ValueError):
            surface.Readout.fit(x, x, features)
        # Constant features cannot imprint a tiled bias on a flat field.
        fixed = torch.ones_like(features)
        for name in ("feature", "shrink"):
            self.assertTrue(torch.allclose(readout.apply(name, x, fixed), x, atol=1e-6))

    def test_detail_reads_only_committed_output_ticks(self):
        import torch

        from phase3.surface import readout_hooks

        def apply(name, image, h):
            self.assertEqual(name, "shrink")
            self.assertEqual(h.shape[2], image.shape[2])
            return h[0, 0, :, 0, 0]

        cal = SimpleNamespace(apply=apply)
        for n, right in [(16, 1), (16, 0), (32, 0)]:
            obs, act = readout_hooks(cal, "shrink", lambda _m, _p, h: h * 2)
            x = torch.arange(1 + n + right).reshape(1, 1, -1, 1, 1)
            video = torch.zeros(1, 3, n, 1, 1)
            with self.assertRaises(ValueError):
                act(None, (), video)
            obs(None, (), x)
            with self.assertRaises(ValueError):
                obs(None, (), x)
            self.assertTrue(
                torch.equal(act(None, (), video), torch.arange(1, n + 1) * 2)
            )
            with self.assertRaises(ValueError):
                act(None, (), video)
        obs(None, (), torch.zeros(1, 1, n, 1, 1))
        with self.assertRaises(ValueError):
            act(None, (), video)

    def test_contrast_projection_is_frame_local_constant_safe_and_bounded(self):
        import torch

        from phase3.surface import high, preserve

        t = torch.Generator().manual_seed(118)
        x = torch.rand(4, 32, 48, generator=t)
        detail = high(x)
        x[2] = 0
        change = -0.15 * detail
        correction = preserve(x, change)
        self.assertTrue(torch.isfinite(correction).all())
        self.assertTrue(torch.equal(correction[2], change[2]))
        self.assertTrue(torch.allclose(correction[:2], preserve(x[:2], change[:2])))
        self.assertLess(
            float(correction[0].abs().mean()), 0.1 * float(change[0].abs().mean())
        )
        self.assertTrue(
            torch.all((correction - change).abs() <= high(x).abs() * 0.20001 + 1e-6)
        )
        with self.assertRaises(ValueError):
            preserve(x[0], change[0])

    def test_synthetic_readout_refuses_other_images_or_missing_ticks(self):
        import torch

        from phase3.surface import Readout

        single = torch.zeros(1, 3, 1, 48, 64)
        views = single.expand(1, 3, 9, 48, 64)
        h = torch.zeros(1, 128, 9, 12, 16)

        def extract(x):
            self.assertTrue(x is views)
            return x, h

        def shift(x):
            self.assertTrue(x is single)
            return views

        readout = Readout.from_view(single, shift, extract)
        self.assertTrue(torch.equal(readout.apply("feature", views, h), views))
        with self.assertRaises(ValueError):
            Readout.from_view(views, shift, extract)
        with self.assertRaises(ValueError):
            Readout.from_view(single, lambda x: views[:, :, :8], extract)
        with self.assertRaises(ValueError):
            Readout.from_view(single, shift, lambda x: (views, h[:, :, :-1]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class IntervalConditioning(unittest.TestCase):
    def test_group_is_silent_only_when_all_eight_ticks_are_quiet(self):
        from phase3.interval_cues import classify

        x = np.zeros((23, 1920), np.int16)
        self.assertEqual(classify(x), ((True, True), (False, False)))
        x[12] = 30000
        self.assertEqual(classify(x), ((True, False), (True, False)))
        x[12] = 0
        x[15] = 30000
        self.assertEqual(classify(x), ((True, False), (False, False)))
        x[7] = 720
        self.assertEqual(classify(x), ((False, False), (False, False)))
        with self.assertRaises(ValueError):
            classify(x[:22])

    def test_mixed_text_cannot_directly_change_old_or_padded_queries(self):
        import torch

        from phase3.interval_cues import SPATIAL as n
        from phase3.interval_cues import IntervalCue

        state = IntervalCue("cpu")
        p = np.zeros((23, 1920), np.int16)
        p[8] = 3000
        k, v = torch.ones(1, 8, 6), torch.ones(1, 8, 6) * 2

        def function(q, k, v, heads, mask=None):
            return q + k.mean(dim=1, keepdim=True) + v.mean(dim=1, keepdim=True)

        read = state.wrap(function, 2 * k, 3 * v)
        addr = state.mask.data_ptr()
        for g, start in [(12, 8), (4, 0), (2, 0)]:
            q = torch.zeros(1, g * n, 6)
            for name, gain in (
                ("cue0", 0.0),
                ("cueBefore", 1.0),
                ("cueFull", 1.0),
                ("cueSoft", 0.5),
            ):
                state.stage(name, p)
                state.select("onset")
                original = read(q, k, v, 2)
                expected = torch.full_like(q, 3)
                expected[:, n * start : n * (start + 1)] += 5 * gain
                self.assertTrue(torch.equal(original, expected))
                state.select("speaking")
                self.assertTrue(torch.equal(read(q, k, v, 2), torch.full_like(q, 3)))
                state.stage(name, p)
                state.select("quiet")
                self.assertTrue(torch.equal(read(q, k, v, 2), torch.full_like(q, 3)))
                self.assertEqual(state.mask.data_ptr(), addr)
        with self.assertRaises(ValueError):
            read(q[:, :n], k, v, 2)
        self.assertEqual(q.abs().sum().item(), 0)

    def test_two_steps_and_layer_banks_never_alias_or_survive_installation(self):
        import torch

        from phase3.interval_cues import LAYERS, WINDOW, IntervalCue

        state = IntervalCue("cpu")

        def read(q, k, v, heads, mask=None):
            return q + k + v

        blocks = [
            SimpleNamespace(
                attn2=SimpleNamespace(
                    k_norm=torch.nn.Identity(), attention_function=read
                )
            )
            for _ in range(48)
        ]
        model = SimpleNamespace(transformer_blocks=blocks)
        bank = SimpleNamespace(
            exchange=None,
            source={"quiet": [torch.full((1, 1, 1), float(i)) for i in range(384)]},
        )
        q = torch.zeros((1, WINDOW, 1))
        state.mask.fill_(1)
        for step in range(2):
            with (
                self.assertRaisesRegex(RuntimeError, "reset"),
                state.install(model, bank, step),
            ):
                for i, b in enumerate(blocks):
                    k = torch.zeros((1, 1, 1))
                    x = b.attn2.attention_function(q, k, k, 1)
                    self.assertEqual(
                        float(x[0, 0, 0]),
                        2 * (8 * i + step) + 2 if i in LAYERS else 0,
                    )
                raise RuntimeError("reset")
            self.assertTrue(all(b.attn2.attention_function is read for b in blocks))
        bank.exchange = True
        with self.assertRaises(ValueError), state.install(model, bank, 0):
            pass


class ReferenceTimeline(unittest.TestCase):
    def test_origin_keeps_missing_camera_time_missing(self):
        from phase3 import media_clock as clock

        ref = np.array([[1, 2], [3, 4], [5, 6]])
        meta = {"key": "case-1-call07", "reference": ref, "gap": 3}
        fixed = clock.correct(meta)
        np.testing.assert_equal(fixed["reference"], [[np.nan, np.nan], [1, 2], [3, 4]])
        np.testing.assert_equal(meta["reference"], ref)
        self.assertEqual(fixed["gap"], 3)
        for case in (2, 3, 4):
            np.testing.assert_equal(clock.positions(f"case-{case}-call02", ref), ref)
        for key in ("case-0-call07", "case-3-call09", "unexpected", "case-1-call07-1"):
            with self.assertRaises(ValueError):
                clock.origin(key)

    def test_movie_audio_offset_is_signed_and_silence_is_not_a_clock(self):
        from phase3.media_clock import match

        a, b = np.zeros(57), np.zeros(43)
        a[30], b[15] = 1, 0.5
        for x, y, lag in [(a, b, 15), (b, a, -15), (b, b, 0)]:
            shift, corr = match(x, y)
            self.assertEqual(shift, lag)
            self.assertAlmostEqual(corr, 1)
        for v in (np.zeros(11), np.ones(1), np.full(33, np.nan), np.zeros((8, 2))):
            with self.assertRaises(ValueError):
                match(a, v)

    def test_unpaired_holdouts_fail_even_if_the_count_is_correct(self):
        import itertools

        import pandas as pd

        from phase3.records import detail as e

        p = pd.DataFrame(
            itertools.product(
                [f"case-{c}" for c in range(1, 5)],
                [40, 88, 132],
                e.SURFACE_METHODS + ["burst", "subdued", "adaptive"],
            ),
            columns=["case", "tick", "method"],
        )
        p = p.assign(
            psnr=40,
            fine=1.0,
            middle=1,
            err=1,
            strength=1,
            movement=1,
            phase_bias=0,
            change=0,
            limit=0,
        )
        e.verify_surface(p, validation=True)
        for name, val in (
            ("tick", 88),
            ("tick", 0),
            ("movement", 0),
            ("fine", np.inf),
            ("limit", 7),
        ):
            corrupt = p.copy()
            corrupt.loc[0, name] = val
            with self.assertRaises(ValueError):
                e.verify_surface(corrupt, validation=True)


class TechnicalQuality(unittest.TestCase):
    def test_sparse_sampling_excludes_dropped_ticks(self):
        from phase3.score_iqa import indices, samples

        for phase in range(25):
            take = samples(160, 89 + phase)
            self.assertEqual(len(set(take)), 8)
            self.assertFalse(np.any((take + phase + 89) % 25 == 24))
            self.assertTrue(np.all((take >= 0) & (take < 160)))
        for n, k in [(24, 1), (48, 3), (240, 3), (469, 3)]:
            groups = list(indices(n))
            self.assertEqual(len(groups), k)
            ticks = np.concatenate([i for _, i in groups])
            self.assertEqual(len(set(ticks)), 16 * k)
            offset = 89 + (76 * 32 if n == 48 else 0)
            self.assertFalse(np.any((4 * ticks + offset) % 25 == 24))
            self.assertTrue(np.all((ticks >= 0) & (ticks < 8 * n)))
        with self.assertRaises(ValueError):
            samples(8, 24)
        with self.assertRaises(ValueError):
            list(indices(444))

    def test_complete_technical_cohort(self):
        import itertools

        import pandas as pd

        from phase3 import iqa_report as iq

        ids = [
            [j, *a]
            for g in iq.score_iqa.PANELS.values()
            for j in g
            for a in itertools.product(*iq.design(j))
        ]
        df = pd.DataFrame(
            ids, columns=["job", "key", "shift", "method", "panel", "width", "n"]
        )
        df["mean"], df["minimum"], df["spread"] = 64.0, 60.0, 2.0
        iq.verify(df)
        for broken in [
            df.iloc[1:],
            df[df.job != "final"],
            pd.concat([df, df.tail(1)]),
            df.assign(minimum=70),
            df.assign(spread=np.nan),
        ]:
            with self.assertRaises(ValueError):
                iq.verify(broken)


class PairedEvidence(unittest.TestCase):
    def test_every_full_grid_reuse_must_match_pixels_and_state(self):
        import itertools

        import pandas as pd

        from phase3.records.compute import verify_integrated

        jobs = ["packed512", "packed640"]
        methods = ["native", "exact", "joint"]
        cases = [
            f"case-{c}-{name}" for name in ("call02", "call07") for c in range(1, 5)
        ]
        checks = pd.DataFrame(
            itertools.product(jobs, cases, methods, [0, 8, 16, 24]),
            columns=["job", "key", "method", "shift"],
        ).assign(noise=True, pixels=True, state=True)
        exact = checks.method.eq("exact")
        checks["experiment"] = np.where(
            checks.job.eq("packed512"),
            np.where(exact, "final", "stack"),
            np.where(exact, "packed640", "wide6"),
        )
        checks["variant"] = checks.method.mask(exact, "checkpoint")
        caches = pd.DataFrame({"job": jobs}).assign(
            schedule_fills=2,
            schedule_hits=34,
            schedule_changes=0,
            replays=36,
            silent_reuses=2,
            audio_calls=18,
            fast_continuations=8,
            fused=30,
        )
        speed = pd.DataFrame(
            [*itertools.product(jobs, methods), ("packed640", "checkpoint")],
            columns=["job", "method"],
        ).assign(blocks=158, p50=500, p95=550)
        verify_integrated(speed, checks, caches)
        for name in ("experiment", "variant"):
            with self.assertRaisesRegex(ValueError, "paired control"):
                verify_integrated(speed, checks.assign(**{name: "other"}), caches)
        for key in ("noise", "state", "pixels"):
            bad = checks.copy()
            bad.loc[17, key] = False
            with self.assertRaises(ValueError):
                verify_integrated(speed, bad, caches)
        with self.assertRaises(ValueError):
            verify_integrated(speed, checks.iloc[:-1], caches)
        with self.assertRaises(ValueError):
            verify_integrated(speed, checks, caches.assign(replays=35))

    def test_profile_accounts_for_preroll_and_counts_each_kernel_once(self):
        import json
        import tempfile
        from pathlib import Path

        from phase3.records.compute import kernel_table

        config = {
            "calibrate": True,
            "shared": True,
            "normalized_text": True,
            "cue_cache": True,
            "pixels": True,
        }
        events = {
            "kernels": [
                {"name": "ampere_catarray", "total_ms": 1.25, "count": 2},
                {"name": "flash_fwd_kernel", "total_ms": 2.75, "count": 1},
            ]
        }
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / "profilep"
            p.mkdir()
            (p / "protocol.json").write_text(json.dumps(config))
            for tick in [64, 80]:
                (p / f"pass{tick}.json").write_text(json.dumps(events))
            for replays in (12, 24):
                (p / "complete.json").write_text(
                    json.dumps(
                        {
                            "passes": 2,
                            "eager": 0,
                            "replays": replays,
                            "thermal_us": {"SW": 0, "HW": 0},
                        }
                    )
                )
                if replays != 24:
                    with self.assertRaisesRegex(ValueError, "Unmatched GPU"):
                        kernel_table(root, ("profilep",))
                else:
                    table = kernel_table(root, ("profilep",))
                    self.assertEqual(table.ms.sum(), 8)
                    self.assertEqual(table.calls.sum(), 6)
                    self.assertEqual(set(table.method), {"attention", "copy"})

    def test_archived_cells_and_encoded_packets_must_cover_the_protocol(self):
        import pandas as pd

        from phase3.evidence import cohort, verify_codec

        a = pd.DataFrame({"case": ["a", "a", "b", "b"], "phase": [0, 16, 16, 0]})
        cohort(a, case=["a", "b"], phase=[0, 16])
        for bad in (a.iloc[:2], pd.concat([a, a.iloc[:1]])):
            with self.assertRaisesRegex(ValueError, "Unexpected cohort"):
                cohort(bad, case=["a", "b"], phase=[0, 16])
        p = pd.DataFrame({"key": ["x", "x"], "method": "balance", "shift": 0})
        codec = pd.DataFrame(
            {
                "key": "x",
                "method": "balance",
                "shift": 0,
                "packets": 2,
                "span": [1, 2, 4, 8],
                "bytes": [32, 24, 21, 22],
            }
        )
        sizes = pd.DataFrame(
            [{"method": "balance", "variant": "single16", "bytes": 32}]
        )
        verify_codec(p, codec, sizes)
        with self.assertRaisesRegex(ValueError, "codec inputs"):
            verify_codec(p, codec.iloc[:3], sizes)
        with self.assertRaisesRegex(ValueError, "baseline sizes"):
            verify_codec(p, codec, sizes.assign(bytes=16))

    def test_full_movie_equivalence_is_stricter_than_crop_equivalence(self):
        import pandas as pd

        from phase3.report import exactness

        df = pd.DataFrame(
            [
                ("checkpoint", True, True, True, True),
                ("exact", True, True, True, True),
                ("balance", True, False, False, True),
                ("native", True, False, False, False),
            ],
            columns=["method", "same_rng", "same_rgb", "same_crop", "same_state"],
        )
        exactness(df)
        for i, field in [
            (1, "same_rgb"),
            (1, "same_crop"),
            (2, "same_state"),
            (3, "same_rng"),
        ]:
            bad = df.copy()
            bad.at[i, field] = False
            with self.assertRaises(ValueError):
                exactness(bad)

    def test_uniformly_missing_samples_cannot_pass_as_paired(self):
        import pandas as pd

        from phase3.report import MEASURES, coverage, stride

        spec = {"methods": ["native", "match"], "cases": [0], "shifts": [0]}
        cases = [{"key": "test", "warnings": [], "offset": 60, "pause": [1, 1.56]}]
        clips, packets, seams = [], [], []
        for method in spec["methods"]:
            row = {"key": "test", "shift": 0, "method": method}
            step = stride(method)
            clips.append(dict(row, stress=False, look_ms=40 * (step + 7)))
            packets.extend(dict(row, stress=False, tick=t) for t in range(0, 224, step))
            for t in (4, 20, 36, 52):
                mode = "mid" if t in (20, 52) else "block"
                seams.append(dict(row, mode=mode, t=t, **dict.fromkeys(MEASURES, 1.0)))
        c, p, s = map(pd.DataFrame, [clips, packets, seams])
        coverage(spec, cases, c, p, s)
        for cut_p, cut_s in [
            (p[p.tick < 192], s),
            (p, s[s.t < 52]),
            (p, s.assign(flash=np.nan)),
        ]:
            with self.assertRaises(ValueError):
                coverage(spec, cases, c, cut_p, cut_s)

    def test_cumulative_thermal_check(self):
        from phase3.thermal import counters, verify

        status = "SW Thermal Slowdown : Not Active\n HW Thermal Slowdown : Not Active\n"
        record = (
            status + "SW Thermal Slowdown  : 789 us\n   HW Thermal Slowdown : 1 us\n"
        )
        self.assertEqual(counters(record), {"SW": 789, "HW": 1})
        self.assertEqual(verify(counters(record), counters(record)), {"SW": 0, "HW": 0})
        for candidate in [record.replace("789", "790"), record.replace("1 us", "0 us")]:
            with self.assertRaises(RuntimeError):
                verify(counters(record), counters(candidate))
        for bad in [status, record + record]:
            with self.assertRaises(ValueError):
                counters(bad)

    def tables(self):
        import pandas as pd

        clips = pd.DataFrame(
            [
                {"key": "unit", "shift": 0, "method": method, "peak_gib": 53.0}
                for method in ("native", "match")
            ]
        )
        packets = pd.DataFrame(
            [
                {"key": "unit", "shift": 0, "method": "native", "tick": 0, "ms": 541},
                {"key": "unit", "shift": 0, "method": "match", "tick": 0, "ms": 420},
                {"key": "unit", "shift": 0, "method": "match", "tick": 16, "ms": 380},
            ]
        )
        return clips, packets

    def test_pair_includes_both_halves(self):
        from phase3.report import timings

        clips, packets = self.tables()
        t = timings(clips, packets)
        self.assertEqual(t.loc["match", "p50"], 800)
        self.assertEqual(t.loc["match", "late"], 0)
        packets.loc[2, "ms"] = 641
        self.assertEqual(timings(clips, packets).loc["match", "late"], 1)

    def test_quarter_deadline_independent_of_block_sum(self):
        from phase3.report import timings

        clips, packets = self.tables()
        packets.loc[1, "ms"] = 310
        packets.loc[2, "ms"] = 320
        packets.loc[3] = ["unit", 0, "match", 8, 321]
        packets.loc[4] = ["unit", 0, "match", 24, 300]
        packets = packets.sort_values("tick", kind="stable")
        t = timings(clips, packets, window=8)
        self.assertEqual(t.loc["match", "p50"], 1251)
        self.assertEqual(t.loc["match", "late"], 1)
        self.assertEqual(t.loc["native", "late"], 0)
        with self.assertRaises(ValueError):
            timings(clips, packets)
        with self.assertRaises(ValueError):
            timings(clips, packets, window=4)

    def test_missing_or_unpaired_never_gets_a_score(self):
        from phase3.report import timings

        clips, packets = self.tables()
        for incomplete in (
            packets.iloc[:2],
            packets.iloc[1:],
            packets.iloc[[0, 2, 1]],
            packets.iloc[[0, 1, 1]],
            packets.assign(ms=np.nan),
            packets.assign(ms=-1),
        ):
            with self.assertRaises(ValueError):
                timings(clips, incomplete)

    def test_censored_unseen_and_first_reopening(self):
        from phase3.report import reopening

        x = [0.0] * 30 + [0.15] * 30
        d = {"pause": (0.6, 1.2), "offset": 0, "gaps": x, "reference": x}
        self.assertEqual(reopening(d)["reopen_ms"], 0)
        for values in [[None] * 60, [0.12] * 60, [0.0] * 60]:
            t = reopening(dict(d, gaps=values))
            self.assertTrue(np.isnan(t["reopen_ms"]))
            self.assertFalse(t["reopen_seen"])
        # Tick 25 is present, five ticks ahead of the reference opening.
        self.assertEqual(
            reopening(dict(d, gaps=[0.0] * 25 + [0.12] * 35))["reopen_ms"], -200
        )


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
class AttentionBehavior(unittest.TestCase):
    def test_quiet_value_edit_preserves_keys_and_audio(self):
        import torch

        from phase3.values import AREAS, build, quiet_value

        q = torch.ones(1, 3, 8)
        q[:, 0] = 0
        spoken = 3 * torch.ones_like(q)
        slots = SimpleNamespace(
            active=[None] * 384,
            source={"quiet": [q] * 384, "speaking": [spoken] * 384, "onset": [q] * 384},
        )
        info = build(slots)
        self.assertEqual(info["changed"]["calmAll"], 96)
        for name, (a, b) in AREAS.items():
            for i, tensor in enumerate(slots.source[name]):
                if i % 8 in (2, 3) and a <= i // 8 < b:
                    self.assertTrue(torch.equal(tensor, q * 0.75))
                else:
                    self.assertIs(tensor, q)
        self.assertTrue(torch.equal(quiet_value(q, q), q))
        with self.assertRaises(ValueError):
            build(slots)

    def test_grouped_arithmetic_calls_one_kernel_per_expression(self):
        import torch

        from phase3.affine import MapRows

        def run(x, s, a, residual):
            y = x.unflatten(1, (3, 2)) * s.unsqueeze(2)
            return (
                y.flatten(1, 2) + a if residual else (y + a.unsqueeze(2)).flatten(1, 2)
            )

        op = SimpleNamespace(run=run)
        x = torch.arange(24).view(1, 6, 4).float()
        rows = x[:, ::2]
        m = MapRows(op, rows)
        dense = rows.repeat_interleave(2, 1)
        self.assertTrue(torch.equal(x * (1 + m) + m, x * (1 + dense) + dense))
        self.assertTrue(torch.equal(x + x * m, x + x * dense))

    def test_rotation_changes_only_selected_anchor_columns(self):
        import torch

        from phase3.rephase import BLOCK, OFFSET, AnchorShift, Bands

        bands = Bands(2, 4, torch.tensor([0.7, 1.1]), torch.tensor([0, 1]))
        ctrl = AnchorShift(bands, [1])
        with self.assertRaises(ValueError):
            AnchorShift(bands, [7])
        rot = torch.rand(1, 2, BLOCK * 3, 4, generator=torch.Generator().manual_seed(8))
        inputs = rot.cos(), rot.sin()
        saved = [x.clone() for x in inputs]
        for sign in (1, 0, -1):
            ctrl.select(sign)
            out = ctrl.apply(inputs)
            goal = rot.clone()
            goal[:, 1, :BLOCK, 1] += sign * OFFSET * 1.1
            torch.testing.assert_close(out, (goal.cos(), goal.sin()))
            for i in range(2):
                self.assertTrue(torch.equal(inputs[i], saved[i]))
                self.assertTrue(
                    torch.equal(out[i][:, :, BLOCK:], inputs[i][:, :, BLOCK:])
                )
                if sign == 0:
                    self.assertTrue(torch.equal(out[i], saved[i]))

    def test_sink_rotation_matches_full_attention_recompute(self):
        import torch

        from phase3.rephase import BLOCK, FRAME, OFFSET, Bands, change, choose

        gen = torch.Generator().manual_seed(85)
        bands = Bands(2, 4, torch.tensor([0.7, 1.1]), torch.tensor([0, 1]))
        x = torch.randn((1, 5, 16), generator=gen)
        y = torch.randn((1, 3 * BLOCK, 16), generator=gen)
        initial = y.clone()
        q = x.reshape(5, 2, 8).transpose(0, 1)

        def score(k):
            logits = q @ k.reshape(-1, 2, 8).permute(1, 2, 0) / (8**0.5)
            return (
                logits.softmax(-1)[..., :BLOCK]
                .reshape(2, 5, 4, FRAME)
                .sum(-1)
                .mean((0, 1))
            )

        a, delta = change(x, y, bands)
        torch.testing.assert_close(score(y), a)
        for i, sign in enumerate((1, -1)):
            for j, col in enumerate([2, 9]):
                # Two padding pairs. Temporal frequencies in columns 2
                # and 5 belong to different heads, with split real/imag.
                z = y.clone()
                angle = sign * bands.frequencies[j] * OFFSET
                u = y[:, :BLOCK, col]
                v = y[:, :BLOCK, col + 4]
                z[:, :BLOCK, col] = u * angle.cos() - v * angle.sin()
                z[:, :BLOCK, col + 4] = v * angle.cos() + u * angle.sin()
                torch.testing.assert_close(score(z) - a, delta[i, j], atol=2e-7, rtol=0)
        torch.testing.assert_close(y, initial)
        probe = torch.tensor([[1.0, 1.0, 0.1], [1.0, -0.1, 0.1]])[..., None].expand(
            -1, -1, 4
        )
        self.assertEqual(choose(probe).tolist(), [True, False, False])
        self.assertFalse(choose(torch.zeros_like(probe)).any())

    def test_exposure_follows_an_anchor_with_bounded_correction(self):
        import torch

        from phase3.portrait import Exposure

        gen = torch.Generator().manual_seed(87)
        ref = torch.randint(40, 205, (1, 48, 64, 3), generator=gen, dtype=torch.uint8)
        ref = ref.repeat_interleave(8, 1).repeat_interleave(8, 2)
        first = torch.roll(ref, 16, 2) + 12
        blank = torch.full_like(first, 20)
        anchor = Exposure(ref, (224, 162, 88))
        pair = anchor(torch.cat([first, blank]))
        self.assertTrue(torch.equal(pair[1:], blank))
        self.assertLessEqual(int(pair[:1].int().sub(first).abs().max()), 8)
        self.assertTrue(torch.equal(pair[:1, :, :42], first[:, :, :42]))
        self.assertLess(int(pair[0, 174, 240, 0]), int(first[0, 174, 240, 0]) - 5)
        # Neither replacing the suffix nor another invocation changes the prefix.
        self.assertTrue(torch.equal(pair[:1], anchor(first)))
        self.assertTrue(torch.equal(pair[:1], anchor(torch.cat([first, ref]))[:1]))
        self.assertTrue(torch.equal(Exposure(blank, (224, 162, 88))(ref), ref))
        with self.assertRaises(ValueError):
            Exposure(ref, (12, 30, 100))

    def test_narrowed_residual_keeps_both_real_endpoints_and_restores_hooks(self):
        from contextlib import ExitStack

        import torch
        from torch import nn

        from phase3.halo import divide, narrow
        from phase3.support import Crop

        class Conv(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv3d(2, 2, (3, 1, 1))

            def forward(self, x, causal=False):
                return self.conv(torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2))

        class ResnetBlock3D(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1, self.conv2 = Conv(), Conv()
                self.norm3, self.conv_shortcut = nn.Identity(), nn.Identity()

            def forward(self, x):
                y = self.conv1(x, causal=False)
                return self.conv_shortcut(self.norm3(x)) + self.conv2(
                    y.sin(), causal=False
                )

        stage = ResnetBlock3D()
        x = torch.randn(1, 2, 9, 3, 3)
        want = stage(x)
        for left in range(3):
            for right in range(3):
                cut = slice(left, 9 - right)
                with ExitStack() as cleanup:
                    self.assertTrue(narrow(cleanup, stage, Crop(9, 9, cut)))
                    torch.testing.assert_close(stage(x), want[:, :, cut])
                torch.testing.assert_close(stage(x), want)
        with self.assertRaises(ValueError):
            divide(3)

    def test_motion_head_knows_only_its_current_and_previous_tick(self):
        import torch

        from phase3.detail import OutputHead, difference, linear, project

        weights = DetailLayer.filters()
        head = OutputHead(weights, "cpu", temporal=True)
        x = torch.randint(40, 150, (32, 16, 24, 3), dtype=torch.uint8)
        y = head(x)
        self.assertTrue(torch.equal(y[:16], head(x[:16])))
        self.assertTrue(torch.equal(y[16:], head(x[16:])))
        changed = x.clone()
        changed[11] = 90
        outside = [k for k in range(32) if k not in (11, 12)]
        self.assertTrue(torch.equal(head(changed)[outside], y[outside]))
        normalized = head(x.float() / 127.5 - 1, normalized=True)
        torch.testing.assert_close(y, normalized, rtol=0, atol=1)
        before = None
        for i in range(32):
            a = x[i, :, :, 1].numpy()
            pair = project(a, weights), project(a, linear())
            expected = difference(pair, before if i % 16 else None, 0.25)
            np.testing.assert_allclose(
                y[i, :, :, 1].numpy(), expected.round().clip(0, 255), atol=1
            )
            before = pair
        with self.assertRaises(ValueError):
            head(x[:3])

    def test_subpixel_phase_order_no_temporal_coupling(self):
        import torch

        from phase3.detail import OutputHead, project

        w = DetailLayer.filters()
        x = torch.randint(256, (3, 40, 48, 3), dtype=torch.uint8)
        head = OutputHead(w, "cpu")
        y = head(x)
        before = x.float() / 127.5 - 1
        restored = head(before, normalized=True)
        torch.testing.assert_close(y, restored, atol=1, rtol=0)
        torch.testing.assert_close(before, x.float() / 127.5 - 1)
        self.assertEqual(tuple(y.shape), (3, 50, 60, 3))
        self.assertTrue(torch.equal(y[:1], head(x[:1])))
        for c in range(3):
            expected = project(x[2, :, :, c].numpy(), w).round().clip(0, 255)
            np.testing.assert_allclose(y[2, :, :, c].numpy(), expected, atol=1)
        with self.assertRaises(ValueError):
            head(x[:, :, 1:])

    def test_cue_slots_change_contents_without_replacing_graph_inputs(self):
        from types import SimpleNamespace

        import torch

        from phase3.cues import CueSlots

        profiles = ("speaking", "quiet", "onset")
        cache = SimpleNamespace(projections=[])
        for offset in (0, 100):
            outputs = {
                (name, step): torch.full((2, 2), offset + i * 10 + step)
                for i, name in enumerate(profiles)
                for step in range(2)
            }
            cache.projections.append(
                SimpleNamespace(outputs=outputs, steps=2, frozen=True)
            )
        slots = CueSlots(cache, profiles)
        addresses = [x.data_ptr() for x in slots.active]
        original = [[x.clone() for x in slots.source[name]] for name in profiles]
        for i in (1, 1, 2, 0, 1, 0):
            slots.stage(profiles[i])
            self.assertEqual(addresses, [x.data_ptr() for x in slots.active])
            for slot, target in zip(slots.active, original[i], strict=True):
                self.assertTrue(torch.equal(slot, target))
        self.assertEqual(slots.switches, 5)
        self.assertEqual(slots.bytes, 128)
        with self.assertRaises(ValueError):
            slots.stage("unknown")
        self.assertEqual(slots.profile, "speaking")

        def factory(active, banks):
            self.assertEqual(set(banks), {"onset", "quiet"})

            def exchange(left, right):
                self.assertIs(left, active)
                for a, b in zip(left, right, strict=True):
                    tmp = a.clone()
                    a.copy_(b)
                    b.copy_(tmp)

            return exchange

        # Use a clean copy because staging just overwrote a live bank.
        for i, profile in enumerate(profiles):
            for dst, source in zip(
                (
                    p.outputs[profile, step]
                    for p in cache.projections
                    for step in (0, 1)
                ),
                original[i],
                strict=True,
            ):
                dst.copy_(source)
        compact = CueSlots(cache, profiles, swap=factory)
        self.assertEqual(compact.bytes, 0)
        for i in (1, 1, 2, 0, 2, 1, 0, 1, 2, 1):
            compact.stage(profiles[i])
            self.assertEqual(addresses, [x.data_ptr() for x in compact.active])
            self.assertEqual(set(compact.source), set(profiles) - {profiles[i]})
            for a, b in zip(compact.active, original[i], strict=True):
                self.assertTrue(torch.equal(a, b))
            for k, bank in compact.source.items():
                for a, b in zip(bank, original[profiles.index(k)], strict=True):
                    self.assertTrue(torch.equal(a, b))
        self.assertEqual(compact.switches, 9)
        cache.projections[0].frozen = False
        with self.assertRaises(ValueError):
            CueSlots(cache, profiles)

    def test_chunk_rows_use_distinct_bf16_values_and_reject_partial_groups(self):
        import torch

        from phase3.shared import GroupRows, verify_groups

        for n in (4, 768, 1200):
            x = torch.randn(1, 3 * n, 16, dtype=torch.bfloat16)
            s = torch.randn(1, 3, 48, dtype=x.dtype)
            t = s.repeat_interleave(n, dim=1)
            verify_groups(t, n)
            a, b, c = t.chunk(3, dim=-1)
            shift, scale, gate = (GroupRows(v, n) for v in s.chunk(3, dim=-1))
            self.assertTrue(torch.equal(x * (1 + b) + a, x * (1 + scale) + shift))
            self.assertTrue(torch.equal(x * c, x * gate))
            with self.assertRaises(ValueError):
                x[:, 1:] * gate
            t[:, n + 1, 0] = 50
            with self.assertRaises(ValueError):
                verify_groups(t, n)
            with self.assertRaises(ValueError):
                verify_groups(t, n + 1)

    def test_appearance_only_uses_the_current_tick_and_fixed_start(self):
        import torch

        from phase3.appearance import GAINS, Calibrate

        c = Calibrate(spatial=True)
        x = torch.randn(1, 8, 12, 7, 6)
        c.observe(None, None, x)
        first = c.anchor
        c.observe(None, None, x + 10)
        self.assertIs(first, c.anchor)
        for name in GAINS:
            y = first.correct(x, name)
            z = first.correct(x[:, :, :3], name)
            torch.testing.assert_close(z, y[:, :, :3])
            if name != "still":
                torch.testing.assert_close(y.flip(-1), first.correct(x.flip(-1), name))
        # A constant per-channel shift cannot imprint reference geometry.
        torch.testing.assert_close(
            torch.diff(first.correct(x, "center"), dim=4), torch.diff(x, dim=4)
        )
        fixed = torch.zeros_like(x)
        result = first.correct(fixed, "balance")
        self.assertTrue(torch.isfinite(result).all())
        self.assertLessEqual(float(result.abs().max()), 0.15 * float(first.scale.max()))

    def test_stationary_adjustment_has_no_access_to_later_frames(self):
        import torch

        from phase3.appearance import Stationary

        x = torch.ones(1, 2, 8, 7, 7)
        ref = Stationary.observe(x)
        now = x.clone()
        now[:, :, 0, 3, 3] += 0.05
        now[:, :, 1:] += 0.8
        y = ref.apply(now)
        torch.testing.assert_close(y[:, :, :1], ref.apply(now[:, :, :1]))
        torch.testing.assert_close(y[:, :, 1:], now[:, :, 1:])
        self.assertGreater(
            float(now[:, :, 0, 3, 3].mean()), float(y[:, :, 0, 3, 3].mean())
        )
        torch.testing.assert_close(ref.apply(x), x)
        with self.assertRaises(ValueError):
            ref.apply(now[:, :, :, :-1])

    def test_position_alias_and_step_guard(self):
        from types import SimpleNamespace

        import torch

        from phase3.shared import coordinates, ensure_uniform

        x = torch.zeros(1, 8, 4)
        x[:, :4] = 2.0
        a = SimpleNamespace(timesteps=x, ar_current_slice=slice(4, 8))
        ensure_uniform(a, a)
        x[0, 7, 0] = 0.000001
        with self.assertRaises(ValueError):
            ensure_uniform(a, a)
        self.assertEqual(coordinates((x[:, :2],)), coordinates((x[:, :2],)))
        self.assertNotEqual(coordinates((x[:, :2],)), coordinates((x[:, :2].clone(),)))
        self.assertNotEqual(coordinates((x[:, :2],)), coordinates((x[:, 1:3],)))
        self.assertNotEqual(coordinates((x,)), coordinates((x.transpose(1, 2),)))

    def test_overlap_correction_is_local_and_fixed_point(self):
        import torch

        from phase3.boundary import shift, split_shift

        now = torch.randn(1, 4, 17, 6, 9)
        prev = now[:, :, :1].clone() + 0.07
        s, w = (torch.tensor(curve(n)).float().reshape(1, 1, -1, 1, 1) for n in (3, 9))
        for mode in ("band", "motion", None):

            def update(tab, mode=mode):
                if not mode:
                    shift(prev, tab, w)
                else:
                    split_shift(prev, tab, s, w, mode)

            z = now.clone()
            update(z)
            torch.testing.assert_close(z[:, :, :1], prev)
            torch.testing.assert_close(z[:, :, 10:], now[:, :, 10:], rtol=0, atol=0)
            again = z.clone()
            update(again)
            torch.testing.assert_close(z, again)

    def test_frequency_filter_is_dc_preserving_and_has_no_wrap(self):
        import torch

        from phase3.spectral import lowpass, spatial_filter

        f = spatial_filter("cpu")
        torch.testing.assert_close(f.sum(1), torch.ones(192))
        self.assertGreater(f[0, 1], f[0, 15] * 40)
        torch.testing.assert_close(f, f.T)
        r = torch.randn(1, 192, 8)
        self.assertEqual(float(lowpass(torch.cat((r, -r), 1), f).abs().max()), 0.0)
        with self.assertRaises(ValueError):
            lowpass(torch.zeros(1, 191, 8), f)

    def test_sink_only_changes_current_first_step_video_queries(self):
        from types import SimpleNamespace

        import torch

        from phase3.spectral import SinkResidual

        m = SinkResidual(SimpleNamespace(device="cpu"))
        x = torch.randn((1, 2304, 8), dtype=torch.bfloat16)
        y = torch.zeros_like(x)
        k = (0, 8)
        self.assertTrue(torch.equal(y, m(k, x, x, x, 1, y)))
        m.select(0.1)
        self.assertIs(y, m((1, 8), x, x, x, 1, y))
        self.assertIs(y, m((0, 10), x, x, x, 1, y))
        self.assertIs(y, m((0, 7), x, x, x, 1, y))
        z = m(k, x, x, x, 1, y)
        self.assertTrue(torch.equal(z[:, :1536], y[:, :1536]))
        self.assertFalse(torch.equal(y, z))
        self.assertTrue(torch.equal(z[:, -192:], z[:, -384:-192]))

    def test_audio_mask_uses_native_suffix_positions(self):
        from types import SimpleNamespace

        import torch

        from phase3.locality import LocalAudio, window

        a, b = window("cpu")
        self.assertEqual(torch.where(a[0])[0].tolist(), list(range(62, 74)))
        self.assertEqual(torch.where(a[2])[0].tolist(), list(range(78, 90)))
        self.assertEqual(torch.where(b[2])[0].tolist(), list(range(90)))
        g = LocalAudio(SimpleNamespace(device="cpu"))
        q = torch.zeros((1, 384, 8))
        k = torch.zeros((1, 96, 8))
        v = k.clone()
        v[:, 94:] = 10
        self.assertTrue(torch.equal(g((0, 34), q, k, v, 1, q), q))
        g.select("localfull")
        out = g((0, 34), q, k, v, 1, q)
        self.assertEqual(float(out[:, :192].abs().max()), 0.0)
        self.assertGreater(float(out[:, -1].mean()), 0.0)
        self.assertIs(q, g((0, 32), q, k, v, 1, q))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class CrossScaleTests(unittest.TestCase):
    def test_both_directions_with_the_same_gate(self):
        import torch

        from phase3.shared import CrossRows

        def read(table, n, x, index):
            return (
                table[index].view(1, 1, -1, table.size(-1))
                + x.view(n, 1, table.size(0), -1)[:, :, index]
            ).unbind(2)

        kernel = SimpleNamespace(run=lambda x, s, b, skip: x * s + b)
        shared = CrossRows(kernel)
        block = SimpleNamespace(get_ada_values=read)
        torch.manual_seed(1)
        for width in (4096, 2048):
            table = torch.randn(5, width, dtype=torch.bfloat16)
            t = torch.randn(1, 1, 4 * width, dtype=torch.bfloat16)
            g = torch.randn(1, 1, width, dtype=torch.bfloat16)
            x = torch.randn(1, 11, width, dtype=torch.bfloat16)
            for idx in (slice(0, 2), slice(2, 4)):
                scale, shift, gate = shared.read(block, table, 1, t, g, idx)
                correct = read(table[:4], 1, t, idx)
                self.assertTrue(torch.equal(gate, g + table[4]))
                self.assertTrue(
                    torch.equal(
                        x * (1 + scale) + shift, x * (1 + correct[0]) + correct[1]
                    )
                )
        shared.finish(1)
        with self.assertRaises(ValueError):
            shared.read(block, table, 1, t, g, slice(2, 4))
        shared.read(block, table, 1, t, g, slice(0, 2))
        with self.assertRaises(ValueError):
            shared.finish(1)
        with self.assertRaises(ValueError):
            shared.read(block, table, 1, t.clone(), g, slice(2, 4))


class AffinityTests(unittest.TestCase):
    def test_same_observed_windows_and_sign(self):
        from phase3.score_phonetic import score_curve

        emb = np.random.default_rng(2).normal(size=(60, 18))
        voiced = np.ones(60, dtype=bool)
        voiced[10:20] = False
        for dt in range(-3, 4):
            for blank in (0, 1):
                result = score_curve(emb, emb[blank:], voiced, start=blank, delay=dt)
                self.assertEqual(result["windows"], 31)
                self.assertEqual(result["lag_ms"], 40 * dt)
                self.assertEqual(result["best"], 0)
                self.assertEqual(result["distance"] == 0, dt == 0)

    def test_real_packet_mismatch(self):
        from phase3.score_phonetic import score_curve

        emb = np.random.default_rng(3).normal(size=(60, 18))
        voiced = np.ones(60, dtype=bool)
        perturbed = np.roll(emb, 4, axis=0)
        result = score_curve(emb, perturbed, voiced)
        self.assertEqual(result["lag_ms"], 160)
        with self.assertRaises(ValueError):
            score_curve(emb, perturbed[:-1], voiced)
        with self.assertRaises(ValueError):
            score_curve(emb, perturbed, ~voiced)


if __name__ == "__main__":
    unittest.main()
