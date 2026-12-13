"""Restore the frozen sampler and speech control weights for offline comparisons."""

import torch
from torch import nn

TEACHER_SIGMAS = (1.0, 0.98125, 0.909375, 0.421875, 0.0)
STUDENT_SIGMAS = (1.0, 0.909375, 0.0)


class LowRankResidual(nn.Module):
    def __init__(self, incoming: int, outgoing: int, rank: int):
        super().__init__()
        if not 1 <= rank <= min(incoming, outgoing):
            raise ValueError("Invalid LoRA rank")
        self.down = nn.Linear(incoming, rank, bias=False)
        self.up = nn.Linear(rank, outgoing, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.up(self.down(value.float())).to(value.dtype)


class StateProjection(nn.Module):
    """Frame-aligned speech occupancy, onset and offset -> embedding residual."""

    def __init__(self, dimension: int):
        super().__init__()
        self.projection = nn.Linear(3, dimension, bias=True)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, features):
        if features.ndim != 3 or features.shape[-1] != 3:
            raise ValueError("State features must be [batch, video_tokens, 3]")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("Non-finite speech-state labels")
        return self.projection(features.float())


class AdapterBank(nn.Module):
    def __init__(self, model: nn.Module, targets: list[str], rank: int = 16):
        super().__init__()
        if not targets or len(set(targets)) != len(targets):
            raise ValueError("Provide distinct, explicit LoRA targets")
        projection = model.get_submodule("patchify_proj")
        if not isinstance(projection, nn.Linear):
            raise TypeError("Expected the pinned LTX video input projection")
        self.state = StateProjection(projection.out_features)
        self.residuals = nn.ModuleList()
        self.targets = list(targets)
        self.rank = rank
        self.features = None
        self.handles = []
        for path in targets:
            layer = model.get_submodule(path)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"LoRA target is not linear: {path}")
            self.residuals.append(
                LowRankResidual(layer.in_features, layer.out_features, rank)
            )
        self.to(device=projection.weight.device, dtype=torch.float32)

    def attach(self, model: nn.Module):
        if self.handles:
            raise RuntimeError("Adapters already attached")

        def state_hook(module, args, output):
            if self.features is None:
                raise RuntimeError("Explicit speech-state labels are required")
            if self.features.shape[:2] != output.shape[:2]:
                raise ValueError("State labels do not align with video tokens")
            return output + self.state(self.features).to(output.dtype)

        self.handles.append(
            model.get_submodule("patchify_proj").register_forward_hook(state_hook)
        )
        for path, residual in zip(self.targets, self.residuals):

            def hook(module, args, output, residual=residual):
                return output + residual(args[0]).to(output.dtype)

            self.handles.append(model.get_submodule(path).register_forward_hook(hook))

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.features = None

    @classmethod
    def restore(cls, path, model, *, base_sha256: str):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if payload["schema_version"] != 1 or payload["base_sha256"] != base_sha256:
            raise ValueError("Adapter base checkpoint/version mismatch")
        bank = cls(model, payload["targets"], payload["rank"])
        bank.load_state_dict(payload["state"], strict=True)
        return bank


class SamplerAdapter(nn.Module):
    def __init__(self, model, targets, rank=16):
        super().__init__()
        if not targets or len(targets) != len(set(targets)):
            raise ValueError("Explicit distinct targets required")
        self.targets, self.rank, self.handles = list(targets), rank, []
        self.residuals = nn.ModuleList()
        for name in self.targets:
            layer = model.get_submodule(name)
            if not isinstance(layer, nn.Linear):
                raise TypeError("Not a native linear projection: " + name)
            self.residuals.append(
                LowRankResidual(layer.in_features, layer.out_features, rank)
            )
        self.to(device=next(model.parameters()).device, dtype=torch.float32)

    def attach(self, model):
        if self.handles:
            raise RuntimeError("Adapter already attached")
        for name, residual in zip(self.targets, self.residuals):

            def hook(module, args, output, residual=residual):
                return output + residual(args[0]).to(output.dtype)

            self.handles.append(model.get_submodule(name).register_forward_hook(hook))

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @classmethod
    def restore(cls, path, model, base_sha256):
        d = torch.load(path, weights_only=True, map_location="cpu")
        if (
            d.get("schema") != "avatar_paired_euler_lora_v1"
            or d.get("base_sha256") != base_sha256
            or d.get("teacher_sigmas") != list(TEACHER_SIGMAS)
            or d.get("student_sigmas") != list(STUDENT_SIGMAS)
            or d.get("safe_to_deploy") is not False
        ):
            raise ValueError("Adapter checkpoint/schedule/schema mismatch")
        result = cls(model, d["targets"], d["rank"])
        result.load_state_dict(d["state"], strict=True)
        return result
