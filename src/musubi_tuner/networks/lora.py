# LoRA network module: currently conv2d is not fully supported
# reference:
# https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# https://github.com/cloneofsimo/lora/blob/master/lora_diffusion/lora.py

import ast
import math
import os
import re
from typing import Any, Dict, List, Optional, Type, Union
from transformers import CLIPTextModel
import torch
import torch.nn as nn

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

HUNYUAN_TARGET_REPLACE_MODULES = ["MMDoubleStreamBlock", "MMSingleStreamBlock"]


class LoRAModule(torch.nn.Module):
    """
    replaces forward method of the original Linear, instead of replacing the original Linear module.
    """

    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier=1.0,
        lora_dim=4,
        alpha=1,
        dropout=None,
        rank_dropout=None,
        module_dropout=None,
        split_dims: Optional[List[int]] = None,
    ):
        """
        if alpha == 0 or None, alpha is rank (no scaling).

        split_dims is used to mimic the split qkv of multi-head attention.
        """
        super().__init__()
        self.lora_name = lora_name

        if org_module.__class__.__name__ in ("Conv2d", "Conv3d"):
            in_dim = org_module.in_channels
            out_dim = org_module.out_channels
        else:
            in_dim = org_module.in_features
            out_dim = org_module.out_features

        self.lora_dim = lora_dim
        self.split_dims = split_dims

        if split_dims is None:
            if org_module.__class__.__name__ == "Conv2d":
                kernel_size = org_module.kernel_size
                stride = org_module.stride
                padding = org_module.padding
                self.lora_down = torch.nn.Conv2d(in_dim, self.lora_dim, kernel_size, stride, padding, bias=False)
                self.lora_up = torch.nn.Conv2d(self.lora_dim, out_dim, (1, 1), (1, 1), bias=False)
            elif org_module.__class__.__name__ == "Conv3d":
                kernel_size = org_module.kernel_size
                stride = org_module.stride
                padding = org_module.padding
                self.lora_down = torch.nn.Conv3d(in_dim, self.lora_dim, kernel_size, stride, padding, bias=False)
                self.lora_up = torch.nn.Conv3d(self.lora_dim, out_dim, (1, 1, 1), (1, 1, 1), bias=False)
            else:
                self.lora_down = torch.nn.Linear(in_dim, self.lora_dim, bias=False)
                self.lora_up = torch.nn.Linear(self.lora_dim, out_dim, bias=False)

            torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            torch.nn.init.zeros_(self.lora_up.weight)
        else:
            # conv2d not supported
            assert sum(split_dims) == out_dim, "sum of split_dims must be equal to out_dim"
            assert org_module.__class__.__name__ == "Linear", "split_dims is only supported for Linear"
            # print(f"split_dims: {split_dims}")
            self.lora_down = torch.nn.ModuleList(
                [torch.nn.Linear(in_dim, self.lora_dim, bias=False) for _ in range(len(split_dims))]
            )
            self.lora_up = torch.nn.ModuleList([torch.nn.Linear(self.lora_dim, split_dim, bias=False) for split_dim in split_dims])
            for lora_down in self.lora_down:
                torch.nn.init.kaiming_uniform_(lora_down.weight, a=math.sqrt(5))
            for lora_up in self.lora_up:
                torch.nn.init.zeros_(lora_up.weight)

        if type(alpha) == torch.Tensor:
            alpha = alpha.detach().float().cpu().item()  # without casting, bf16 causes error
        alpha = self.lora_dim if alpha is None or alpha == 0 else alpha
        self.scale = alpha / self.lora_dim
        self.register_buffer("alpha", torch.tensor(alpha))  # for save/load

        # same as microsoft's
        self.multiplier = multiplier
        self.org_module = org_module  # remove in applying
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        # honored by the training forward too, so LoRANetwork.set_enabled(False) yields the
        # frozen base everywhere (e.g. the MiniMax-H3 teacher-matching forward)
        self.enabled = True

        # Used by _rank_dropout_mask to locate the rank dim in lx; saved now since
        # org_module is deleted in apply_to() before forward() ever runs.
        self._rank_dropout_is_conv = org_module.__class__.__name__ in ("Conv2d", "Conv3d")

        # T-LoRA: default all-ones mask so ``lx * mask`` is a no-op until
        # LoRANetwork.set_timestep_mask rebinds / updates it. persistent=False
        # keeps the training-only buffer out of saved state_dict / safetensors.
        self.register_buffer(
            "_timestep_mask",
            torch.ones(1, self.lora_dim, dtype=torch.float32),
            persistent=False,
        )

    def _apply_timestep_mask(self, lx: torch.Tensor) -> torch.Tensor:
        """Elementwise T-LoRA gate on the rank bottleneck (after lora_down).

        ``_timestep_mask`` is ``(1, rank)``. For Linear, rank is always the last
        dim — including 4D+ activations such as K2's text-fusion projector
        ``(B, L, D, rank)`` — so leave the mask as ``(1, rank)`` and let it
        broadcast. Only Conv2d/Conv3d put rank on channel dim 1 and need a
        reshape; do not key off ``lx.ndim`` alone (that breaks Linear 4D).
        """
        mask = self._timestep_mask
        down = self.lora_down[0] if isinstance(self.lora_down, nn.ModuleList) else self.lora_down
        if isinstance(down, nn.Conv2d):
            mask = mask.view(1, -1, 1, 1)
        elif isinstance(down, nn.Conv3d):
            mask = mask.view(1, -1, 1, 1, 1)
        return lx * mask

    def _autocast_enabled_for(self, x):
        if not x.is_floating_point():
            return False
        try:
            return torch.is_autocast_enabled(x.device.type)
        except TypeError:
            return torch.is_autocast_enabled()

    def _rank_dropout_mask(self, lx: torch.Tensor) -> torch.Tensor:
        """Build a per-rank keep/drop mask shaped to broadcast against lx.

        Where the rank dim sits in lx depends on the wrapped module: Conv puts it at
        dim=1 (channels), Linear always puts it last, no matter how many leading
        dims lx has (e.g. a 4D (b, l, d, rank) input, as in krea2's text-fusion
        projector).
        """
        mask = torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout
        extra_dims = lx.dim() - 2
        if extra_dims <= 0:
            return mask
        if self._rank_dropout_is_conv:
            return mask.view(mask.shape[0], mask.shape[1], *([1] * extra_dims))
        else:
            return mask.view(mask.shape[0], *([1] * extra_dims), mask.shape[1])

    def _lora_input(self, x):
        if self.split_dims is None:
            target_dtype = self.lora_down.weight.dtype
        else:
            target_dtype = self.lora_down[0].weight.dtype
        if x.is_floating_point() and x.dtype != target_dtype and not self._autocast_enabled_for(x):
            return x.to(target_dtype)
        return x

    def _match_org_dtype(self, value, org_forwarded):
        """Round ``value`` to the base output dtype.

        Used to bring the LoRA-augmented output back to ``org_forwarded``'s dtype in the
        autocast-free mixed-dtype regime (e.g. fp32 LoRA on a bf16 base). Callers pass the
        full ``org_forwarded + delta`` sum here so the (possibly higher-precision) delta is
        kept through the addition and the result is rounded only once. A no-op when dtypes
        already match (autocast-on / all-fp32 regimes)."""
        if value.is_floating_point() and org_forwarded.is_floating_point() and value.dtype != org_forwarded.dtype:
            return value.to(org_forwarded.dtype)
        return value

    def apply_to(self):
        self.org_forward = self.org_module.forward
        self.org_module.forward = self.forward
        del self.org_module

    def forward(self, x):
        if not self.enabled:
            return self.org_forward(x)

        org_forwarded = self.org_forward(x)

        # module dropout
        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                return org_forwarded

        lora_input = self._lora_input(x)
        if self.split_dims is None:
            lx = self.lora_down(lora_input)
            # T-LoRA gate (identity when mask is all-ones / cleared)
            lx = self._apply_timestep_mask(lx)

            # normal dropout
            if self.dropout is not None and self.training:
                lx = torch.nn.functional.dropout(lx, p=self.dropout)

            # rank dropout
            if self.rank_dropout is not None and self.training:
                lx = lx * self._rank_dropout_mask(lx)

                # scaling for rank dropout: treat as if the rank is changed
                scale = self.scale * (1.0 / (1.0 - self.rank_dropout))  # redundant for readability
            else:
                scale = self.scale

            lx = self.lora_up(lx)

            # Add in the (possibly higher-precision) delta dtype, then round the sum once.
            return self._match_org_dtype(org_forwarded + lx * self.multiplier * scale, org_forwarded)
        else:
            lxs = [self._apply_timestep_mask(lora_down(lora_input)) for lora_down in self.lora_down]

            # normal dropout
            if self.dropout is not None and self.training:
                lxs = [torch.nn.functional.dropout(lx, p=self.dropout) for lx in lxs]

            # rank dropout
            if self.rank_dropout is not None and self.training:
                lxs = [lx * self._rank_dropout_mask(lx) for lx in lxs]

                # scaling for rank dropout: treat as if the rank is changed
                scale = self.scale * (1.0 / (1.0 - self.rank_dropout))  # redundant for readability
            else:
                scale = self.scale

            lxs = [lora_up(lx) for lora_up, lx in zip(self.lora_up, lxs)]

            # Add in the (possibly higher-precision) delta dtype, then round the sum once.
            return self._match_org_dtype(org_forwarded + torch.cat(lxs, dim=-1) * self.multiplier * scale, org_forwarded)


class OrthoTLoRAModule(LoRAModule):
    """Orthogonal T-LoRA: SVD-initialised Q/P/λ with frozen baseline subtraction.

    Adapter contribution (paper / T-LoRA PEFT)::

        P(Q(dropout(x)) · λ · mask) − P₀(Q₀(dropout(x)) · λ₀ · mask)

    At init the trainable and frozen copies match, so ΔW = 0. ``sig_type`` selects
    which singular components to keep (``last`` / ``principal`` / ``middle``);
    ``ortho_init`` chooses the SVD source (``random`` or ``base_layer``).

    Linear-only. Saved checkpoints are distilled back to standard ``lora_down`` /
    ``lora_up`` Kohya LoRA (see ``distill_state_dict``).
    """

    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier=1.0,
        lora_dim=4,
        alpha=1,
        dropout=None,
        rank_dropout=None,
        module_dropout=None,
        split_dims: Optional[List[int]] = None,
        sig_type: str = "last",
        ortho_init: str = "random",
        **kwargs,
    ):
        if split_dims is not None:
            raise ValueError("Ortho T-LoRA does not support split_dims")
        if org_module.__class__.__name__ != "Linear":
            raise ValueError(
                f"Ortho T-LoRA currently supports Linear only, got {org_module.__class__.__name__}"
            )
        sig_type = str(sig_type).strip().lower()
        if sig_type not in ("last", "principal", "middle"):
            raise ValueError(f"sig_type must be last|principal|middle, got {sig_type!r}")
        ortho_init = str(ortho_init).strip().lower()
        if ortho_init not in ("random", "base_layer"):
            raise ValueError(f"ortho_init must be random|base_layer, got {ortho_init!r}")

        super().__init__(
            lora_name,
            org_module,
            multiplier=multiplier,
            lora_dim=lora_dim,
            alpha=alpha,
            dropout=dropout,
            rank_dropout=rank_dropout,
            module_dropout=module_dropout,
            split_dims=None,
        )
        self.sig_type = sig_type
        self.ortho_init = ortho_init
        self._init_ortho_factors(org_module)

    def _pick_components(self, q_src, p_src, s, r):
        """Select *r* singular components.

        random:      q_src=U (in×in), p_src=Vh (out×out)
        base_layer:  q_src=Vh (in×in), p_src=U (out×out)

        Returns q_weight (r, in), p_weight (out, r), lambda (1, r).
        """
        n_components = min(s.shape[0], q_src.shape[0], p_src.shape[1])
        r = min(r, n_components)

        if self.sig_type == "principal":
            q_w = q_src[:r].clone()
            p_w = p_src[:, :r].clone()
            lam = s[None, :r].clone()
        elif self.sig_type == "last":
            q_w = q_src[-r:].clone()
            p_w = p_src[:, -r:].clone()
            lam = s[None, -r:].clone()
        else:  # middle
            start = math.ceil((q_src.shape[0] - r) / 2)
            q_w = q_src[start : start + r].clone()
            start = math.ceil((p_src.shape[1] - r) / 2)
            p_w = p_src[:, start : start + r].clone()
            start = math.ceil((s.shape[0] - r) / 2)
            lam = s[None, start : start + r].clone()
        return q_w, p_w, lam

    def _init_ortho_factors(self, org_module: torch.nn.Module) -> None:
        """SVD-initialise lora_down/up + λ and freeze identical baseline copies."""
        r = self.lora_dim
        in_features = org_module.in_features
        out_features = org_module.out_features
        target_dtype = self.lora_down.weight.dtype
        target_device = self.lora_down.weight.device

        svd_device = target_device
        if svd_device.type == "cpu" and torch.cuda.is_available():
            svd_device = torch.device("cuda")

        if self.ortho_init == "base_layer":
            weight = org_module.weight.data.float().to(svd_device)
            u, s, vh = torch.linalg.svd(weight, full_matrices=True)
            q_w, p_w, lam = self._pick_components(vh, u, s, r)
            del u, s, vh, weight
        else:
            base_m = torch.normal(
                mean=0.0,
                std=1.0 / max(r, 1),
                size=(in_features, out_features),
                device=svd_device,
            )
            u, s, vh = torch.linalg.svd(base_m, full_matrices=True)
            q_w, p_w, lam = self._pick_components(u, vh, s, r)
            del u, s, vh, base_m

        q_w = q_w.to(dtype=target_dtype, device=target_device)
        p_w = p_w.to(dtype=target_dtype, device=target_device)
        lam = lam.to(dtype=target_dtype, device=target_device)

        with torch.no_grad():
            self.lora_down.weight.copy_(q_w)
            self.lora_up.weight.copy_(p_w)

        self.lora_lambda = nn.Parameter(lam)

        # Frozen baseline copies (identical at init → net contribution is zero).
        self.base_A = nn.Linear(in_features, r, bias=False)
        self.base_B = nn.Linear(r, out_features, bias=False)
        with torch.no_grad():
            self.base_A.weight.copy_(q_w)
            self.base_B.weight.copy_(p_w)
        self.base_A.requires_grad_(False)
        self.base_B.requires_grad_(False)
        self.register_buffer("base_lambda", lam.detach().clone(), persistent=True)

        for param in self.parameters():
            param.data = param.data.contiguous()

    def forward(self, x):
        org_forwarded = self.org_forward(x)

        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                return org_forwarded

        lora_input = self._lora_input(x)
        if self.dropout is not None and self.training:
            lora_input = torch.nn.functional.dropout(lora_input, p=self.dropout)

        # Shared T-LoRA mask for trainable and frozen paths. (1, rank) broadcasts
        # over Linear activations shaped (B, rank) or (B, seq, rank).
        mask = self._timestep_mask.to(dtype=lora_input.dtype, device=lora_input.device)
        lam = self.lora_lambda.to(dtype=lora_input.dtype, device=lora_input.device)
        lam_f = self.base_lambda.to(dtype=lora_input.dtype, device=lora_input.device)

        after_A = self.lora_down(lora_input) * lam * mask

        drop_mask = None
        if self.rank_dropout is not None and self.training:
            drop_mask = torch.rand((after_A.size(0), self.lora_dim), device=after_A.device) > self.rank_dropout
            if after_A.ndim == 3:
                drop_mask = drop_mask.unsqueeze(1)
            after_A = after_A * drop_mask
            scale = self.scale * (1.0 / (1.0 - self.rank_dropout))
        else:
            scale = self.scale

        adapter_out = self.lora_up(after_A)

        base_after_A = self.base_A(lora_input) * lam_f * mask
        if drop_mask is not None:
            base_after_A = base_after_A * drop_mask
        base_out = self.base_B(base_after_A)

        delta = (adapter_out - base_out) * self.multiplier * scale
        return self._match_org_dtype(org_forwarded + delta, org_forwarded)

    def distill_to_lora_weights(self, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        """Project trainable−frozen ΔW back to rank-``lora_dim`` Kohya LoRA weights."""
        A = self.lora_down.weight.detach().float()  # (r, in)
        B = self.lora_up.weight.detach().float()  # (out, r)
        lam = self.lora_lambda.detach().float().reshape(-1)  # (r,)

        Af = self.base_A.weight.detach().float()
        Bf = self.base_B.weight.detach().float()
        lamf = self.base_lambda.detach().float().reshape(-1)

        # ΔW = B diag(λ) A − Bf diag(λf) Af, formed via skinny factors (out, 2r) @ (2r, in).
        M = torch.cat([B * lam.unsqueeze(0), -Bf * lamf.unsqueeze(0)], dim=1)  # (out, 2r)
        N = torch.cat([A, Af], dim=0)  # (2r, in)

        # Economy SVD via the smaller side.
        out_f, two_r = M.shape
        if out_f >= two_r:
            # SVD(M) then SVD of mid = S Vh N
            Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
            mid = (Sm.unsqueeze(1) * Vhm) @ N  # (2r, in)
            U2, S2, Vh2 = torch.linalg.svd(mid, full_matrices=False)
            U = Um @ U2
            S = S2
            Vh = Vh2
        else:
            W = M @ N
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

        r = min(self.lora_dim, S.shape[0], U.shape[1], Vh.shape[0])
        U, S, Vh = U[:, :r], S[:r].clamp(min=0.0), Vh[:r, :]
        s_sqrt = S.sqrt()
        lora_up = (U * s_sqrt.unsqueeze(0)).contiguous()
        lora_down = (s_sqrt.unsqueeze(1) * Vh).contiguous()

        save_dtype = dtype if dtype is not None else self.lora_down.weight.dtype
        alpha = self.alpha.detach() if isinstance(self.alpha, torch.Tensor) else torch.tensor(float(self.alpha))
        return {
            "lora_down.weight": lora_down.to("cpu", dtype=save_dtype),
            "lora_up.weight": lora_up.to("cpu", dtype=save_dtype),
            "alpha": alpha.to("cpu", dtype=torch.float32),
        }


class LoRAInfModule(LoRAModule):
    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier=1.0,
        lora_dim=4,
        alpha=1,
        **kwargs,
    ):
        # no dropout for inference
        super().__init__(lora_name, org_module, multiplier, lora_dim, alpha)

        self.org_module_ref = [org_module]  # for reference
        self.network: LoRANetwork = None

    def set_network(self, network):
        self.network = network

    def merge_to(self, sd, dtype, device, non_blocking=False):
        # extract weight from org_module
        org_sd = self.org_module.state_dict()
        weight = org_sd["weight"]
        org_dtype = weight.dtype
        org_device = weight.device
        weight = weight.to(device, dtype=torch.float, non_blocking=non_blocking)  # for calculation

        if dtype is None:
            dtype = org_dtype
        if device is None:
            device = org_device

        if self.split_dims is None:
            # get up/down weight
            down_weight = sd["lora_down.weight"].to(device, dtype=torch.float, non_blocking=non_blocking)
            up_weight = sd["lora_up.weight"].to(device, dtype=torch.float, non_blocking=non_blocking)

            # merge weight
            if len(weight.size()) == 2:
                # linear
                weight = weight + self.multiplier * (up_weight @ down_weight) * self.scale
            elif len(weight.size()) == 4:
                if down_weight.size()[2:4] == (1, 1):
                    # conv2d 1x1
                    weight = (
                        weight
                        + self.multiplier
                        * (up_weight.squeeze(3).squeeze(2) @ down_weight.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                        * self.scale
                    )
                else:
                    # conv2d 3x3
                    conved = torch.nn.functional.conv2d(down_weight.permute(1, 0, 2, 3), up_weight).permute(1, 0, 2, 3)
                    # logger.info(conved.size(), weight.size(), module.stride, module.padding)
                    weight = weight + self.multiplier * conved * self.scale
            elif len(weight.size()) == 5:
                if down_weight.size()[2:5] == (1, 1, 1):
                    # conv3d 1x1x1
                    weight = (
                        weight
                        + self.multiplier
                        * (up_weight.squeeze(4).squeeze(3).squeeze(2) @ down_weight.squeeze(4).squeeze(3).squeeze(2))
                        .unsqueeze(2)
                        .unsqueeze(3)
                        .unsqueeze(4)
                        * self.scale
                    )
                else:
                    conved = torch.nn.functional.conv3d(down_weight.permute(1, 0, 2, 3, 4), up_weight).permute(1, 0, 2, 3, 4)
                    weight = weight + self.multiplier * conved * self.scale
            else:
                raise ValueError(f"Unsupported LoRA target weight shape: {weight.size()}")

            # set weight to org_module
            org_sd["weight"] = weight.to(org_device, dtype=dtype)  # back to CPU without non_blocking
            self.org_module.load_state_dict(org_sd)
        else:
            # split_dims
            total_dims = sum(self.split_dims)
            for i in range(len(self.split_dims)):
                # get up/down weight
                down_weight = sd[f"lora_down.{i}.weight"].to(device, torch.float, non_blocking=non_blocking)  # (rank, in_dim)
                up_weight = sd[f"lora_up.{i}.weight"].to(device, torch.float, non_blocking=non_blocking)  # (split dim, rank)

                # pad up_weight -> (total_dims, rank)
                padded_up_weight = torch.zeros((total_dims, up_weight.size(0)), device=device, dtype=torch.float)
                padded_up_weight[sum(self.split_dims[:i]) : sum(self.split_dims[: i + 1])] = up_weight

                # merge weight
                weight = weight + self.multiplier * (up_weight @ down_weight) * self.scale

            # set weight to org_module
            org_sd["weight"] = weight.to(org_device, dtype)  # back to CPU without non_blocking
            self.org_module.load_state_dict(org_sd)

    # return weight for merge
    def get_weight(self, multiplier=None):
        if multiplier is None:
            multiplier = self.multiplier

        # get up/down weight from module
        up_weight = self.lora_up.weight.to(torch.float)
        down_weight = self.lora_down.weight.to(torch.float)

        # pre-calculated weight
        if len(down_weight.size()) == 2:
            # linear
            weight = self.multiplier * (up_weight @ down_weight) * self.scale
        elif len(down_weight.size()) == 4:
            if down_weight.size()[2:4] == (1, 1):
                # conv2d 1x1
                weight = (
                    self.multiplier
                    * (up_weight.squeeze(3).squeeze(2) @ down_weight.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                    * self.scale
                )
            else:
                # conv2d 3x3
                conved = torch.nn.functional.conv2d(down_weight.permute(1, 0, 2, 3), up_weight).permute(1, 0, 2, 3)
                weight = self.multiplier * conved * self.scale
        elif len(down_weight.size()) == 5:
            if down_weight.size()[2:5] == (1, 1, 1):
                # conv3d 1x1x1
                weight = (
                    self.multiplier
                    * (up_weight.squeeze(4).squeeze(3).squeeze(2) @ down_weight.squeeze(4).squeeze(3).squeeze(2))
                    .unsqueeze(2)
                    .unsqueeze(3)
                    .unsqueeze(4)
                    * self.scale
                )
            else:
                conved = torch.nn.functional.conv3d(down_weight.permute(1, 0, 2, 3, 4), up_weight).permute(1, 0, 2, 3, 4)
                weight = self.multiplier * conved * self.scale
        else:
            raise ValueError(f"Unsupported LoRA weight shape: {down_weight.size()}")

        return weight

    def default_forward(self, x):
        # logger.info(f"default_forward {self.lora_name} {x.size()}")
        lora_input = self._lora_input(x)
        if self.split_dims is None:
            lx = self.lora_down(lora_input)
            lx = self.lora_up(lx)
            org_forwarded = self.org_forward(x)
            # Add in the (possibly higher-precision) delta dtype, then round the sum once.
            return self._match_org_dtype(org_forwarded + lx * self.multiplier * self.scale, org_forwarded)
        else:
            lxs = [lora_down(lora_input) for lora_down in self.lora_down]
            lxs = [lora_up(lx) for lora_up, lx in zip(self.lora_up, lxs)]
            org_forwarded = self.org_forward(x)
            # Add in the (possibly higher-precision) delta dtype, then round the sum once.
            return self._match_org_dtype(org_forwarded + torch.cat(lxs, dim=-1) * self.multiplier * self.scale, org_forwarded)

    def forward(self, x):
        if not self.enabled:
            return self.org_forward(x)
        return self.default_forward(x)


def create_arch_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae: nn.Module,
    text_encoders: List[nn.Module],
    unet: nn.Module,
    neuron_dropout: Optional[float] = None,
    **kwargs,
):
    # add default exclude patterns
    exclude_patterns = kwargs.get("exclude_patterns", None)
    if exclude_patterns is None:
        exclude_patterns = []
    else:
        exclude_patterns = ast.literal_eval(exclude_patterns)

    # exclude if 'img_mod', 'txt_mod' or 'modulation' in the name
    exclude_patterns.append(r".*(img_mod|txt_mod|modulation).*")

    kwargs["exclude_patterns"] = exclude_patterns

    return create_network(
        HUNYUAN_TARGET_REPLACE_MODULES,
        "lora_unet",
        multiplier,
        network_dim,
        network_alpha,
        vae,
        text_encoders,
        unet,
        neuron_dropout=neuron_dropout,
        **kwargs,
    )


def create_network(
    target_replace_modules: List[str],
    prefix: str,
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae: nn.Module,
    text_encoders: List[nn.Module],
    unet: nn.Module,
    neuron_dropout: Optional[float] = None,
    module_class: Type[object] = None,
    module_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs,
):
    """architecture independent network creation"""
    if network_dim is None:
        network_dim = 4  # default
    if network_alpha is None:
        network_alpha = 1.0

    # extract dim/alpha for conv2d, and block dim
    conv_dim = kwargs.get("conv_dim", None)
    conv_alpha = kwargs.get("conv_alpha", None)
    if conv_dim is not None:
        conv_dim = int(conv_dim)
        if conv_alpha is None:
            conv_alpha = 1.0
        else:
            conv_alpha = float(conv_alpha)

    # TODO generic rank/dim setting with regular expression

    # rank/module dropout
    rank_dropout = kwargs.get("rank_dropout", None)
    if rank_dropout is not None:
        rank_dropout = float(rank_dropout)
    module_dropout = kwargs.get("module_dropout", None)
    if module_dropout is not None:
        module_dropout = float(module_dropout)

    # verbose
    verbose = kwargs.get("verbose", False)
    if verbose is not None:
        verbose = True if verbose == "True" else False

    # T-LoRA (timestep-dependent rank masking). Values arrive as strings from --network_args.
    use_timestep_mask = kwargs.get("use_timestep_mask", None)
    if use_timestep_mask is not None:
        use_timestep_mask = str(use_timestep_mask).strip().lower() in ("1", "true", "yes", "on")
    else:
        use_timestep_mask = False
    min_rank = kwargs.get("min_rank", None)
    min_rank = int(min_rank) if min_rank is not None else 1
    alpha_rank_scale = kwargs.get("alpha_rank_scale", None)
    alpha_rank_scale = float(alpha_rank_scale) if alpha_rank_scale is not None else 1.0

    # Orthogonal T-LoRA (SVD Q/P/λ + frozen baseline). Implies timestep masking.
    tlora_ortho = kwargs.get("tlora_ortho", None)
    if tlora_ortho is not None:
        tlora_ortho = str(tlora_ortho).strip().lower() in ("1", "true", "yes", "on")
    else:
        tlora_ortho = False
    sig_type = kwargs.get("sig_type", "last")
    sig_type = str(sig_type).strip().lower() if sig_type is not None else "last"
    ortho_init = kwargs.get("ortho_init", "random")
    ortho_init = str(ortho_init).strip().lower() if ortho_init is not None else "random"

    if tlora_ortho:
        if conv_dim is not None:
            raise ValueError("tlora_ortho does not support conv_dim / Conv LoRA targets")
        if not use_timestep_mask:
            logger.info("tlora_ortho=True: enabling use_timestep_mask automatically")
            use_timestep_mask = True
        if module_class is None:
            module_class = OrthoTLoRAModule
        elif module_class is not OrthoTLoRAModule:
            raise ValueError(
                f"tlora_ortho requires OrthoTLoRAModule, got module_class={module_class}"
            )
        module_kwargs = dict(module_kwargs or {})
        module_kwargs["sig_type"] = sig_type
        module_kwargs["ortho_init"] = ortho_init

    # regular expression for module selection: exclude and include
    exclude_patterns = kwargs.get("exclude_patterns", None)
    if exclude_patterns is not None and isinstance(exclude_patterns, str):
        exclude_patterns = ast.literal_eval(exclude_patterns)
    include_patterns = kwargs.get("include_patterns", None)
    if include_patterns is not None and isinstance(include_patterns, str):
        include_patterns = ast.literal_eval(include_patterns)

    if module_class is None:
        module_class = LoRAModule

    # too many arguments ( ^ω^)･･･
    network = LoRANetwork(
        target_replace_modules,
        prefix,
        text_encoders,
        unet,
        multiplier=multiplier,
        lora_dim=network_dim,
        alpha=network_alpha,
        dropout=neuron_dropout,
        rank_dropout=rank_dropout,
        module_dropout=module_dropout,
        conv_lora_dim=conv_dim,
        conv_alpha=conv_alpha,
        module_class=module_class,
        module_kwargs=module_kwargs,
        exclude_patterns=exclude_patterns,
        include_patterns=include_patterns,
        verbose=verbose,
        use_timestep_mask=use_timestep_mask,
        min_rank=min_rank,
        alpha_rank_scale=alpha_rank_scale,
        tlora_ortho=tlora_ortho,
        sig_type=sig_type,
        ortho_init=ortho_init,
    )

    loraplus_lr_ratio = kwargs.get("loraplus_lr_ratio", None)
    # loraplus_unet_lr_ratio = kwargs.get("loraplus_unet_lr_ratio", None)
    # loraplus_text_encoder_lr_ratio = kwargs.get("loraplus_text_encoder_lr_ratio", None)
    loraplus_lr_ratio = float(loraplus_lr_ratio) if loraplus_lr_ratio is not None else None
    # loraplus_unet_lr_ratio = float(loraplus_unet_lr_ratio) if loraplus_unet_lr_ratio is not None else None
    # loraplus_text_encoder_lr_ratio = float(loraplus_text_encoder_lr_ratio) if loraplus_text_encoder_lr_ratio is not None else None
    if loraplus_lr_ratio is not None:  # or loraplus_unet_lr_ratio is not None or loraplus_text_encoder_lr_ratio is not None:
        network.set_loraplus_lr_ratio(loraplus_lr_ratio)  # , loraplus_unet_lr_ratio, loraplus_text_encoder_lr_ratio)

    return network


class LoRANetwork(torch.nn.Module):
    # only supports U-Net (DiT), Text Encoders are not supported

    def __init__(
        self,
        target_replace_modules: List[str],
        prefix: str,
        text_encoders: Union[List[CLIPTextModel], CLIPTextModel],
        unet: nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: float = 1,
        dropout: Optional[float] = None,
        rank_dropout: Optional[float] = None,
        module_dropout: Optional[float] = None,
        conv_lora_dim: Optional[int] = None,
        conv_alpha: Optional[float] = None,
        module_class: Type[object] = LoRAModule,
        module_kwargs: Optional[Dict[str, Any]] = None,
        modules_dim: Optional[Dict[str, int]] = None,
        modules_alpha: Optional[Dict[str, int]] = None,
        exclude_patterns: Optional[List[str]] = None,
        include_patterns: Optional[List[str]] = None,
        verbose: Optional[bool] = False,
        use_timestep_mask: bool = False,
        min_rank: int = 1,
        alpha_rank_scale: float = 1.0,
        tlora_ortho: bool = False,
        sig_type: str = "last",
        ortho_init: str = "random",
    ) -> None:
        super().__init__()
        self.multiplier = multiplier

        self.lora_dim = lora_dim
        self.alpha = alpha
        self.conv_lora_dim = conv_lora_dim
        self.conv_alpha = conv_alpha
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        self.target_replace_modules = target_replace_modules
        self.prefix = prefix
        self.module_kwargs = module_kwargs or {}
        self.use_timestep_mask = bool(use_timestep_mask)
        self.min_rank = int(min_rank)
        self.alpha_rank_scale = float(alpha_rank_scale)
        self.tlora_ortho = bool(tlora_ortho)
        self.sig_type = str(sig_type)
        self.ortho_init = str(ortho_init)

        self.loraplus_lr_ratio = None
        # self.loraplus_unet_lr_ratio = None
        # self.loraplus_text_encoder_lr_ratio = None

        if modules_dim is not None:
            logger.info("create LoRA network from weights")
        else:
            logger.info(f"create LoRA network. base dim (rank): {lora_dim}, alpha: {alpha}")
            logger.info(
                f"neuron dropout: p={self.dropout}, rank dropout: p={self.rank_dropout}, module dropout: p={self.module_dropout}"
            )
            if self.use_timestep_mask:
                logger.info(
                    f"T-LoRA timestep mask enabled: min_rank={self.min_rank}, alpha_rank_scale={self.alpha_rank_scale}"
                )
            if self.tlora_ortho:
                logger.info(
                    f"Orthogonal T-LoRA enabled: sig_type={self.sig_type}, ortho_init={self.ortho_init}"
                )
            # if self.conv_lora_dim is not None:
            #     logger.info(
            #         f"apply LoRA to Conv2d with kernel size (3,3). dim (rank): {self.conv_lora_dim}, alpha: {self.conv_alpha}"
            #     )
        # if train_t5xxl:
        #     logger.info(f"train T5XXL as well")

        # compile regular expression if specified
        exclude_re_patterns = []
        if exclude_patterns is not None:
            for pattern in exclude_patterns:
                try:
                    re_pattern = re.compile(pattern)
                except re.error as e:
                    logger.error(f"Invalid exclude pattern '{pattern}': {e}")
                    continue
                exclude_re_patterns.append(re_pattern)

        include_re_patterns = []
        if include_patterns is not None:
            for pattern in include_patterns:
                try:
                    re_pattern = re.compile(pattern)
                except re.error as e:
                    logger.error(f"Invalid include pattern '{pattern}': {e}")
                    continue
                include_re_patterns.append(re_pattern)

        # create module instances
        def create_modules(
            is_unet: bool,
            pfx: str,
            root_module: torch.nn.Module,
            target_replace_mods: Optional[List[str]] = None,
            filter: Optional[str] = None,
            default_dim: Optional[int] = None,
        ) -> List[LoRAModule]:
            loras = []
            skipped = []
            for name, module in root_module.named_modules():
                if target_replace_mods is None or module.__class__.__name__ in target_replace_mods:
                    if target_replace_mods is None:  # dirty hack for all modules
                        module = root_module  # search all modules

                    for child_name, child_module in module.named_modules():
                        is_linear = child_module.__class__.__name__ == "Linear"
                        is_conv2d = child_module.__class__.__name__ == "Conv2d"
                        is_conv3d = child_module.__class__.__name__ == "Conv3d"
                        is_conv2d_1x1 = is_conv2d and child_module.kernel_size == (1, 1)
                        is_conv3d_1x1 = is_conv3d and child_module.kernel_size == (1, 1, 1)

                        if is_linear or is_conv2d or is_conv3d:
                            original_name = (name + "." if name else "") + child_name
                            lora_name = f"{pfx}.{original_name}".replace(".", "_")

                            # exclude/include filter
                            excluded = False
                            for pattern in exclude_re_patterns:
                                if pattern.fullmatch(original_name):
                                    excluded = True
                                    break
                            included = False
                            for pattern in include_re_patterns:
                                if pattern.fullmatch(original_name):
                                    included = True
                                    break
                            if excluded and not included:
                                if verbose:
                                    logger.info(f"exclude: {original_name}")
                                continue

                            # filter by name (not used in the current implementation)
                            if filter is not None and filter not in lora_name:
                                continue

                            dim = None
                            alpha = None

                            if modules_dim is not None:
                                # モジュール指定あり
                                if lora_name in modules_dim:
                                    dim = modules_dim[lora_name]
                                    alpha = modules_alpha[lora_name]
                            else:
                                # 通常、すべて対象とする
                                if is_linear or is_conv2d_1x1 or is_conv3d_1x1:
                                    dim = default_dim if default_dim is not None else self.lora_dim
                                    alpha = self.alpha
                                elif self.conv_lora_dim is not None:
                                    dim = self.conv_lora_dim
                                    alpha = self.conv_alpha

                            if dim is None or dim == 0:
                                # skipした情報を出力
                                if is_linear or is_conv2d_1x1 or is_conv3d_1x1 or (self.conv_lora_dim is not None):
                                    skipped.append(lora_name)
                                continue

                            lora = module_class(
                                lora_name,
                                child_module,
                                self.multiplier,
                                dim,
                                alpha,
                                dropout=dropout,
                                rank_dropout=rank_dropout,
                                module_dropout=module_dropout,
                                **self.module_kwargs,
                            )
                            loras.append(lora)

                if target_replace_mods is None:
                    break  # all modules are searched
            return loras, skipped

        # # create LoRA for text encoder
        # # it is redundant to create LoRA modules even if they are not used

        self.text_encoder_loras: List[Union[LoRAModule, LoRAInfModule]] = []
        # skipped_te = []
        # for i, text_encoder in enumerate(text_encoders):
        #     index = i
        #     if not train_t5xxl and index > 0:  # 0: CLIP, 1: T5XXL, so we skip T5XXL if train_t5xxl is False
        #         break
        #     logger.info(f"create LoRA for Text Encoder {index+1}:")
        #     text_encoder_loras, skipped = create_modules(False, index, text_encoder, LoRANetwork.TEXT_ENCODER_TARGET_REPLACE_MODULE)
        #     logger.info(f"create LoRA for Text Encoder {index+1}: {len(text_encoder_loras)} modules.")
        #     self.text_encoder_loras.extend(text_encoder_loras)
        #     skipped_te += skipped

        # create LoRA for U-Net
        self.unet_loras: List[Union[LoRAModule, LoRAInfModule]]
        self.unet_loras, skipped_un = create_modules(True, prefix, unet, target_replace_modules)

        logger.info(f"create LoRA for U-Net/DiT: {len(self.unet_loras)} modules.")
        if verbose:
            for lora in self.unet_loras:
                logger.info(f"\t{lora.lora_name:50} {lora.lora_dim}, {lora.alpha}")

        skipped = skipped_un
        if verbose and len(skipped) > 0:
            logger.warning(
                f"because dim (rank) is 0, {len(skipped)} LoRA modules are skipped / dim (rank)が0の為、次の{len(skipped)}個のLoRAモジュールはスキップされます:"
            )
            for name in skipped:
                logger.info(f"\t{name}")

        # assertion
        names = set()
        for lora in self.text_encoder_loras + self.unet_loras:
            assert lora.lora_name not in names, f"duplicated lora name: {lora.lora_name}"
            names.add(lora.lora_name)

    def prepare_network(self, args):
        """
        called after the network is created
        """
        pass

    def set_multiplier(self, multiplier):
        self.multiplier = multiplier
        for lora in self.text_encoder_loras + self.unet_loras:
            lora.multiplier = self.multiplier

    def set_enabled(self, is_enabled):
        for lora in self.text_encoder_loras + self.unet_loras:
            lora.enabled = is_enabled

    def load_weights(self, file):
        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import load_file

            weights_sd = load_file(file)
        else:
            weights_sd = torch.load(file, map_location="cpu")

        info = self.load_state_dict(weights_sd, False)
        return info

    def apply_to(
        self,
        text_encoders: Optional[nn.Module],
        unet: Optional[nn.Module],
        apply_text_encoder: bool = True,
        apply_unet: bool = True,
    ):
        if apply_text_encoder:
            logger.info(f"enable LoRA for text encoder: {len(self.text_encoder_loras)} modules")
        else:
            self.text_encoder_loras = []

        if apply_unet:
            logger.info(f"enable LoRA for U-Net: {len(self.unet_loras)} modules")
        else:
            self.unet_loras = []

        if len(self.text_encoder_loras) == 0 and len(self.unet_loras) == 0:
            logger.error(
                "No LoRA modules. Please check `--network_module` and `--network_args`"
                " / LoRAモジュールがありません。`--network_module`と`--network_args`を確認してください"
            )
            raise RuntimeError("No LoRA modules found")

        for lora in self.text_encoder_loras + self.unet_loras:
            lora.apply_to()
            self.add_module(lora.lora_name, lora)

    # マージできるかどうかを返す
    def is_mergeable(self):
        return True

    # TODO refactor to common function with apply_to
    def merge_to(self, text_encoders, unet, weights_sd, dtype=None, device=None, non_blocking=False):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as executor:  # 2 workers is enough
            futures = []
            for lora in self.text_encoder_loras + self.unet_loras:
                sd_for_lora = {}
                for key in weights_sd.keys():
                    if key.startswith(lora.lora_name):
                        sd_for_lora[key[len(lora.lora_name) + 1 :]] = weights_sd[key]
                if len(sd_for_lora) == 0:
                    logger.info(f"no weight for {lora.lora_name}")
                    continue

                # lora.merge_to(sd_for_lora, dtype, device)
                futures.append(executor.submit(lora.merge_to, sd_for_lora, dtype, device, non_blocking))

        for future in futures:
            future.result()

        logger.info("weights are merged")

    def set_loraplus_lr_ratio(self, loraplus_lr_ratio):  # , loraplus_unet_lr_ratio, loraplus_text_encoder_lr_ratio):
        self.loraplus_lr_ratio = loraplus_lr_ratio

        logger.info(f"LoRA+ UNet LR Ratio: {self.loraplus_lr_ratio}")
        # logger.info(f"LoRA+ Text Encoder LR Ratio: {self.loraplus_text_encoder_lr_ratio or self.loraplus_lr_ratio}")

    def prepare_optimizer_params(self, unet_lr: float = 1e-4, **kwargs):
        self.requires_grad_(True)
        self._freeze_ortho_baselines()

        all_params = []
        lr_descriptions = []

        def assemble_params(loras, lr, loraplus_ratio):
            param_groups = {"lora": {}, "plus": {}}
            for lora in loras:
                for name, param in lora.named_parameters():
                    if not param.requires_grad:
                        continue
                    if loraplus_ratio is not None and "lora_up" in name:
                        param_groups["plus"][f"{lora.lora_name}.{name}"] = param
                    else:
                        param_groups["lora"][f"{lora.lora_name}.{name}"] = param

            if loraplus_ratio is not None and len(param_groups["plus"]) == 0:
                logger.warning("LoRA+ is not effective for this network type (no 'lora_up' parameters found)")

            params = []
            descriptions = []
            for key in param_groups.keys():
                param_data = {"params": param_groups[key].values()}

                if len(param_data["params"]) == 0:
                    continue

                if lr is not None:
                    if key == "plus":
                        param_data["lr"] = lr * loraplus_ratio
                    else:
                        param_data["lr"] = lr

                if param_data.get("lr", None) == 0 or param_data.get("lr", None) is None:
                    logger.info("NO LR skipping!")
                    continue

                params.append(param_data)
                descriptions.append("plus" if key == "plus" else "")

            return params, descriptions

        if self.unet_loras:
            params, descriptions = assemble_params(self.unet_loras, unet_lr, self.loraplus_lr_ratio)
            all_params.extend(params)
            lr_descriptions.extend(["unet" + (" " + d if d else "") for d in descriptions])

        return all_params, lr_descriptions

    def enable_gradient_checkpointing(self):
        # not supported
        pass

    def prepare_grad_etc(self, unet):
        self.requires_grad_(True)
        self._freeze_ortho_baselines()

    def on_epoch_start(self, unet):
        self.train()

    def on_step_start(self):
        pass

    def _freeze_ortho_baselines(self):
        """Keep Orthogonal T-LoRA frozen copies non-trainable after requires_grad_(True)."""
        for lora in self.text_encoder_loras + self.unet_loras:
            if isinstance(lora, OrthoTLoRAModule):
                lora.base_A.requires_grad_(False)
                lora.base_B.requires_grad_(False)

    def set_timestep_mask(self, timesteps: torch.Tensor, max_timestep: float = 1000.0):
        """Compute and set T-LoRA's timestep-dependent rank mask on all modules.

        Effective rank at diffusion timestep ``t`` (in ``[0, max_timestep]``)::

            frac = ((max_t - t) / max_t).clamp(0, 1) ** alpha_rank_scale
            r_eff = frac * (rank - min_rank) + min_rank

        High noise (large ``t``) uses fewer rank components; low noise uses full rank.
        Musubi's flow-matching timesteps are typically in ``[1, 1000]``, so the default
        ``max_timestep`` is ``1000``. Saved weights remain standard Kohya LoRA — the
        mask is training-only and never persisted.
        """
        if not self.use_timestep_mask:
            return

        # One shared mask per distinct module rank (supports mixed-rank networks).
        masks = getattr(self, "_shared_timestep_masks", None)
        if masks is None or any(m.device != timesteps.device for m in masks.values()):
            masks = {}
            self._timestep_mask_aranges = {}
            for lora in self.text_encoder_loras + self.unet_loras:
                rank = int(getattr(lora, "lora_dim", self.lora_dim))
                if rank not in masks:
                    masks[rank] = torch.zeros(1, rank, device=timesteps.device)
                    self._timestep_mask_aranges[rank] = torch.arange(rank, device=timesteps.device)
                lora._timestep_mask = masks[rank]
            self._shared_timestep_masks = masks

        t = timesteps.float().mean()
        frac = ((max_timestep - t) / max_timestep).clamp(min=0.0, max=1.0)
        frac = frac.pow(self.alpha_rank_scale)
        for rank, mask in masks.items():
            floor = min(float(self.min_rank), float(rank))
            r = (frac * (rank - floor) + floor).clamp(max=float(rank))
            mask.copy_((self._timestep_mask_aranges[rank] < r).to(mask.dtype).unsqueeze(0))

    def clear_timestep_mask(self):
        """Restore full-rank (all-ones) masks for sampling / inference.

        Safe to call even when ``set_timestep_mask`` has never run. Keeps the
        always-a-Tensor invariant so the forward path needs no None guard.
        """
        for shared in (getattr(self, "_shared_timestep_masks", None) or {}).values():
            shared.fill_(1.0)
        # Modules that still hold their local default buffer (never rebound)
        # are already ones; nothing else to do.

    def get_trainable_params(self):
        return self.parameters()

    def save_weights(self, file, dtype, metadata):
        if metadata is not None and len(metadata) == 0:
            metadata = None

        state_dict = self.state_dict()

        # Orthogonal T-LoRA trains with an extra λ + frozen baseline; distill each
        # module back to standard Kohya lora_down/lora_up so safetensors load in
        # ComfyUI / Turbo inference without a special loader.
        if self.tlora_ortho or any(isinstance(m, OrthoTLoRAModule) for m in self.unet_loras):
            state_dict = self._distill_ortho_state_dict(state_dict, dtype)

        if dtype is not None:
            for key in list(state_dict.keys()):
                v = state_dict[key]
                v = v.detach().clone().to("cpu").to(dtype)
                state_dict[key] = v

        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import save_file
            from musubi_tuner.utils import model_utils

            # Precalculate model hashes to save time on indexing
            if metadata is None:
                metadata = {}
            model_hash, legacy_hash = model_utils.precalculate_safetensors_hashes(state_dict, metadata)
            metadata["sshs_model_hash"] = model_hash
            metadata["sshs_legacy_hash"] = legacy_hash

            save_file(state_dict, file, metadata)
        else:
            torch.save(state_dict, file)

    def _distill_ortho_state_dict(
        self, state_dict: Dict[str, torch.Tensor], dtype: Optional[torch.dtype]
    ) -> Dict[str, torch.Tensor]:
        """Replace OrthoTLoRAModule keys with distilled standard LoRA weights."""
        distilled = dict(state_dict)
        for lora in self.text_encoder_loras + self.unet_loras:
            if not isinstance(lora, OrthoTLoRAModule):
                continue
            prefix = lora.lora_name
            # Drop native ortho keys (trainable + frozen).
            for key in list(distilled.keys()):
                if key == prefix or key.startswith(prefix + "."):
                    distilled.pop(key)
            weights = lora.distill_to_lora_weights(dtype=dtype)
            for suffix, tensor in weights.items():
                distilled[f"{prefix}.{suffix}"] = tensor
        return distilled

    def backup_weights(self):
        # 重みのバックアップを行う
        loras: List[LoRAInfModule] = self.text_encoder_loras + self.unet_loras
        for lora in loras:
            org_module = lora.org_module_ref[0]
            if not hasattr(org_module, "_lora_org_weight"):
                sd = org_module.state_dict()
                org_module._lora_org_weight = sd["weight"].detach().clone()
                org_module._lora_restored = True

    def restore_weights(self):
        # 重みのリストアを行う
        loras: List[LoRAInfModule] = self.text_encoder_loras + self.unet_loras
        for lora in loras:
            org_module = lora.org_module_ref[0]
            if not org_module._lora_restored:
                sd = org_module.state_dict()
                sd["weight"] = org_module._lora_org_weight
                org_module.load_state_dict(sd)
                org_module._lora_restored = True

    def pre_calculation(self):
        # 事前計算を行う
        loras: List[LoRAInfModule] = self.text_encoder_loras + self.unet_loras
        for lora in loras:
            org_module = lora.org_module_ref[0]
            sd = org_module.state_dict()

            org_weight = sd["weight"]
            lora_weight = lora.get_weight().to(org_weight.device, dtype=org_weight.dtype)
            sd["weight"] = org_weight + lora_weight
            assert sd["weight"].shape == org_weight.shape
            org_module.load_state_dict(sd)

            org_module._lora_restored = False
            lora.enabled = False

    def apply_max_norm_regularization(self, max_norm_value, device):
        downkeys = []
        upkeys = []
        alphakeys = []
        norms = []
        keys_scaled = 0

        state_dict = self.state_dict()

        # guard: only supported for LoRA (lora_down/lora_up parameterization)
        if self.tlora_ortho or any(isinstance(m, OrthoTLoRAModule) for m in self.unet_loras):
            logger.warning("max_norm_regularization is not supported with Orthogonal T-LoRA")
            return 0, 0.0, 0.0

        if not any("lora_down" in k and "weight" in k for k in state_dict.keys()):
            logger.warning("max_norm_regularization is only supported for LoRA")
            return 0, 0.0, 0.0

        for key in state_dict.keys():
            if "lora_down" in key and "weight" in key:
                downkeys.append(key)
                upkeys.append(key.replace("lora_down", "lora_up"))
                alphakeys.append(key.replace("lora_down.weight", "alpha"))

        for i in range(len(downkeys)):
            down = state_dict[downkeys[i]].to(device)
            up = state_dict[upkeys[i]].to(device)
            alpha = state_dict[alphakeys[i]].to(device)
            dim = down.shape[0]
            scale = alpha / dim

            if up.shape[2:] == (1, 1) and down.shape[2:] == (1, 1):
                updown = (up.squeeze(2).squeeze(2) @ down.squeeze(2).squeeze(2)).unsqueeze(2).unsqueeze(3)
            elif up.shape[2:] == (3, 3) or down.shape[2:] == (3, 3):
                updown = torch.nn.functional.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
            else:
                updown = up @ down

            updown *= scale

            norm = updown.norm().clamp(min=max_norm_value / 2)
            desired = torch.clamp(norm, max=max_norm_value)
            ratio = desired.cpu() / norm.cpu()
            sqrt_ratio = ratio**0.5
            if ratio != 1:
                keys_scaled += 1
                state_dict[upkeys[i]] *= sqrt_ratio
                state_dict[downkeys[i]] *= sqrt_ratio
            scalednorm = updown.norm() * ratio
            norms.append(scalednorm.item())

        return keys_scaled, sum(norms) / len(norms), max(norms)


def create_arch_network_from_weights(
    multiplier: float,
    weights_sd: Dict[str, torch.Tensor],
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    for_inference: bool = False,
    **kwargs,
) -> LoRANetwork:
    return create_network_from_weights(
        HUNYUAN_TARGET_REPLACE_MODULES, multiplier, weights_sd, text_encoders, unet, for_inference, **kwargs
    )


# Create network from weights for inference, weights are not loaded here (because can be merged)
def create_network_from_weights(
    target_replace_modules: List[str],
    multiplier: float,
    weights_sd: Dict[str, torch.Tensor],
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    for_inference: bool = False,
    module_class: Optional[Type[object]] = None,
    module_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> LoRANetwork:
    # get dim/alpha mapping
    modules_dim = {}
    modules_alpha = {}
    for key, value in weights_sd.items():
        if "." not in key:
            continue

        lora_name = key.split(".")[0]
        if "alpha" in key:
            modules_alpha[lora_name] = value
        elif "lora_down" in key:
            dim = value.shape[0]
            modules_dim[lora_name] = dim
            # logger.info(lora_name, value.size(), dim)

    if module_class is None:
        module_class = LoRAInfModule if for_inference else LoRAModule

    network = LoRANetwork(
        target_replace_modules,
        "lora_unet",
        text_encoders,
        unet,
        multiplier=multiplier,
        modules_dim=modules_dim,
        modules_alpha=modules_alpha,
        module_class=module_class,
        module_kwargs=module_kwargs,
    )
    return network
