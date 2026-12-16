"""T-JEPA pretraining with optional SADL (Supply And Demand Loss) integration.

Imports T-JEPA's official Encoder, Predictors, MaskCollator, and optimization
utilities directly from ./t-jepa, and SADL's official CanonicalCapacityMatching
and SIGReg directly from ./SADL, without altering T-JEPA's base architecture.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import random
import sys
import time
from argparse import Namespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
TJEPA_DIR = ROOT / "t-jepa"
SADL_MODEL_DIR = ROOT / "SADL" / "src" / "model"

if str(TJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(TJEPA_DIR))

from src.encoder import Encoder, TabularEncoder  # noqa: E402
from src.mask import MaskCollator  # noqa: E402
from src.predictors import Predictors, TransformerPredictor  # noqa: E402
from src.tjepa_transformer import TransformerEncoderLayer as _TJEPATransformerLayer  # noqa: E402
from src.utils.optim_utils import init_optim  # noqa: E402
from src.utils.train_utils import apply_masks_from_idx, init_weights  # noqa: E402


# Strip dead `_debug_values(((x - norm1.bias) / norm1.weight)[0].T)` autograd
# allocations from t-jepa's TransformerEncoderLayer without modifying ./t-jepa.
def _clean_layer_forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
    x = src
    if self.norm_first:
        sa = self.self_attn(
            self.norm1(x), self.norm1(x), self.norm1(x),
            attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
            need_weights=False, is_causal=is_causal,
        )[0]
        x = x + self.dropout1(sa)
        x = x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x))))))
    else:
        sa = self.self_attn(
            x, x, x,
            attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
            need_weights=False, is_causal=is_causal,
        )[0]
        x = self.norm1(x + self.dropout1(sa))
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm2(x + self.dropout2(ff))
    return x


def _clean_tabular_encoder_forward(self, x):
    x = self.transformer(x)
    x = self.dropout1(x)
    x = self.layernorm1(x)
    x = self.fc(x)
    x = self.dropout2(x)
    x = self.layernorm2(x)
    return x


_TJEPATransformerLayer.forward = _clean_layer_forward
TabularEncoder.forward = _clean_tabular_encoder_forward


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Import official SADL classes without colliding with t-jepa's `src` package
_sadl_reg_mod = _load_module_from_path(
    "sadl_regularizers", SADL_MODEL_DIR / "collapse_study" / "regularizers.py"
)
_sadl_module_mod = _load_module_from_path(
    "sadl_module", SADL_MODEL_DIR / "module.py"
)
CanonicalCapacityMatching = _sadl_reg_mod.CanonicalCapacityMatching
VISRegularizer = _sadl_reg_mod.VISRegularizer
GaussianQQRegularizer = _sadl_reg_mod.GaussianQQRegularizer
SIGReg = _sadl_module_mod.SIGReg


@dataclass
class TJEPAHyperparams:
    # Architecture
    model_dim_hidden: int = 128
    model_dim_feedforward: int = 512
    model_num_layers: int = 8
    model_num_heads: int = 4
    model_dropout_prob: float = 0.005
    model_layer_norm_eps: float = 1e-5
    model_act_func: str = "relu"
    model_feature_type_embedding: bool = False
    model_feature_index_embedding: bool = False
    n_cls_tokens: int = 1  # [REG] tokens in T-JEPA

    # Predictor
    pred_type: str = "transformer"
    pred_embed_dim: int = 64
    pred_num_layers: int = 4
    pred_num_heads: int = 4
    pred_dim_feedforward: int = 256
    pred_p_dropout: float = 0.005
    pred_layer_norm_eps: float = 1e-5
    pred_activation: str = "relu"

    # Masking (aligned with T-JEPA)
    mask_allow_overlap: bool = False
    mask_min_ctx_share: float = 0.15
    mask_max_ctx_share: float = 0.40
    mask_min_trgt_share: float = 0.15
    mask_max_trgt_share: float = 0.40
    mask_num_preds: int = 4
    mask_num_encs: int = 1

    # Optimization
    batch_size: int = 512
    epochs: int = 60
    exp_start_lr: float = 0.0
    exp_lr: float = 5e-4
    exp_final_lr: float = 0.0
    exp_warmup: int = 5
    exp_weight_decay: float = 0.0
    exp_final_weight_decay: float = 0.0
    exp_ipe_scale: float = 1.0
    exp_scheduler: bool = True
    exp_weight_decay_scheduler: bool = False
    exp_gradient_clipping: float = 1.0
    model_ema_start: float = 0.996
    model_ema_end: float = 1.0
    init_type: str = "trunc_normal"
    use_amp_bf16: bool = True

    # SADL integration
    use_sadl: bool = False
    sadl_demand_reg: str = "visreg"  # "visreg", "sigreg", or "qq" (all from SADL repo)
    sadl_sigreg_weight: float = 0.2  # lambda_D (demand regularizer weight)
    sadl_bridge_weight: float = 0.05  # lambda_S (supply bridge weight; 0.0 = D-only ablation)
    sadl_ridge: float = 1e-3
    sadl_snr: float = 9.0
    sadl_demand_alpha: float = 0.5
    sadl_mode: str = "reference_excitation_free_energy"
    sadl_sigreg_knots: int = 17
    sadl_sigreg_num_proj: int = 256
    sadl_visreg_eps: float = 1e-12
    sadl_pooling: str = "full_tokens"  # "tokens", "mean_pool", "both", "full_mean_pool", "full_tokens", "full_hybrid"
    sadl_full_batch_size: int = 256  # sub-batch size for unmasked SADL view (0 = full batch)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fast_in_embbed_sample(encoder: Encoder, x: torch.Tensor, mask=None) -> torch.Tensor:
    """GPU-native equivalent of Encoder.in_embbed_sample avoiding CPU sklearn OHE.

    In T-JEPA, categorical columns in `x` already hold integer category indices
    in 0..C-1; OneHotEncoder + argmax is algebraically identical to `.long()`.
    """
    x_num = x[:, encoder.idx_num_features]
    if len(encoder.idx_cat_features) > 0:
        cat_indices = [x[:, col_idx].long() for col_idx in encoder.idx_cat_features]
    else:
        cat_indices = None

    out = encoder.tokenizer(x_num, cat_indices)
    out = encoder.pe(out)

    if encoder.feature_type_embedding is not None:
        feature_type_embeddings = encoder.feature_type_embedding(encoder.feature_types)
        feature_type_embeddings = torch.unsqueeze(feature_type_embeddings, 0).repeat(
            out.size(0), 1, 1
        )
        if encoder.n_cls_tokens > 0:
            feature_type_embeddings = torch.cat(
                [
                    torch.zeros(
                        out.size(0),
                        encoder.n_cls_tokens,
                        encoder.hidden_dim,
                        device=out.device,
                    ),
                    feature_type_embeddings,
                ],
                dim=1,
            )
        out = out + feature_type_embeddings

    if mask is not None:
        out = apply_masks_from_idx(out, mask)

    if encoder.feature_index_embedding is not None:
        feature_index_embeddings = encoder.feature_index_embedding(
            encoder.feature_indices
        )
        feature_index_embeddings = torch.unsqueeze(feature_index_embeddings, 0).repeat(
            out.size(0), 1, 1
        )
        out = out + feature_index_embeddings

    return out


def patch_encoder_fast_embed(encoder: Encoder) -> None:
    """Bind fast GPU-native embedding method onto an official T-JEPA Encoder instance."""
    encoder.in_embbed_sample = lambda x, mask=None: _fast_in_embbed_sample(encoder, x, mask)


def build_tjepa_models(
    hp: TJEPAHyperparams,
    num_features: list[int],
    cardinalities: list[tuple[int, int]],
    D: int,
    device: torch.device,
    verbose: bool = False,
) -> tuple[Encoder, Encoder, Predictors]:
    args_ns = Namespace(
        n_cls_tokens=hp.n_cls_tokens,
        model_act_func=hp.model_act_func,
    )

    # Suppress verbose tabulate prints during multi-seed sweeps unless requested
    if not verbose:
        orig_enc_print = Encoder.print_params
        orig_pred_print = Predictors.print_params
        Encoder.print_params = lambda self: None
        Predictors.print_params = lambda self: None
    try:
        context_encoder = Encoder(
            idx_num_features=num_features,
            cardinalities=cardinalities,
            hidden_dim=hp.model_dim_hidden,
            num_layers=hp.model_num_layers,
            num_heads=hp.model_num_heads,
            p_dropout=hp.model_dropout_prob,
            layer_norm_eps=hp.model_layer_norm_eps,
            gradient_clipping=0.0,  # applied via fast clip_grad_value_ in training loop
            feature_type_embedding=hp.model_feature_type_embedding,
            feature_index_embedding=hp.model_feature_index_embedding,
            dim_feedforward=hp.model_dim_feedforward,
            device=device,
            args=args_ns,
        )
        predictors = Predictors(
            pred_type=hp.pred_type,
            hidden_dim=hp.model_dim_hidden,
            pred_embed_dim=hp.pred_embed_dim,
            num_features=D,
            num_layers=hp.pred_num_layers,
            num_heads=hp.pred_num_heads,
            p_dropout=hp.pred_p_dropout,
            layer_norm_eps=hp.pred_layer_norm_eps,
            activation=hp.pred_activation,
            device=device,
            cardinalities=cardinalities,
            pred_dim_feedforward=hp.pred_dim_feedforward,
        )
    finally:
        if not verbose:
            Encoder.print_params = orig_enc_print
            Predictors.print_params = orig_pred_print

    for m in context_encoder.modules():
        init_weights(m, init_type=hp.init_type)

    target_encoder = copy.deepcopy(context_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    context_encoder.to(device)
    target_encoder.to(device)
    predictors.to(device)

    patch_encoder_fast_embed(context_encoder)
    patch_encoder_fast_embed(target_encoder)

    return context_encoder, target_encoder, predictors


def count_trainable_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _per_column_batched_sadl(
    sadl_reg: nn.Module,
    h_full: torch.Tensor,
    z_full: torch.Tensor,
    ref_cache: dict[int, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Exact batched per-column SADL eliminating between-column PE covariance spoofing.

    For tabular data with T tokens and hidden dim d, flattening [B, T, d] -> [B*T, d]
    mixes between-column positional-encoding variance (rank up to min(T-1, d)) into
    supply capacity k. When T > d, fixed column offsets alone give k ~ 1 even under
    total sample collapse. Computing excitation k_exc, transmission k_tr, and
    endpoint excitation q_exc *within each column t independently* (batched [T, d, d])
    measures 100% pure sample-to-sample variation for any T/d ratio.
    """
    # h_full, z_full: [B, T, D] -> transpose to [T, B, D]
    with torch.autocast(device_type=h_full.device.type, enabled=False):
        h_tb = h_full.transpose(0, 1).float()  # [T, B, D]
        z_tb = z_full.transpose(0, 1).float()  # [T, B, D]
        T, B, D = h_tb.shape
        snr = float(sadl_reg.snr)
        ridge = float(sadl_reg.ridge)
        eps = float(sadl_reg.eps)
        alpha = float(sadl_reg.demand_alpha)
        max_logdet = D * math.log1p(snr)
        eye = torch.eye(D, device=h_tb.device, dtype=torch.float32).unsqueeze(0)  # [1, D, D]

        # 1. Demand regularizer D(Z) on [T, B, D] (already pure sample-wise per column)
        output_loss = sadl_reg.output_regularizer(z_tb)
        if B in ref_cache:
            d0 = ref_cache[B]
        else:
            sadl_reg._output_collapse_reference.fill_(float("nan"))
            sadl_reg._collapse_reference_valid = False
            d0 = sadl_reg._collapse_reference(z_tb).detach().clone()
            ref_cache[B] = d0

        # Per-column statistics (within-column centering across B)
        z_det = z_tb.detach()
        h_c = h_tb - h_tb.mean(dim=1, keepdim=True)  # [T, B, D]
        z_c = z_det - z_det.mean(dim=1, keepdim=True)  # [T, B, D]
        inv_b = 1.0 / float(B)

        cov_h = torch.bmm(h_c.transpose(1, 2), h_c) * inv_b  # [T, D, D]
        cov_z = torch.bmm(z_c.transpose(1, 2), z_c) * inv_b  # [T, D, D]
        cov_hz = torch.bmm(h_c.transpose(1, 2), z_c) * inv_b  # [T, D, D]

        # 2. Per-column relative excitation capacity k_exc(H_t) and q_exc(Z_t)
        energy_h = h_tb.square().mean(dim=(1, 2)).clamp_min(eps).view(T, 1, 1)
        energy_z = z_det.square().mean(dim=(1, 2)).clamp_min(eps).view(T, 1, 1)
        _, logdet_h = torch.linalg.slogdet(eye + snr * (cov_h / energy_h))
        k_exc_t = (logdet_h / max_logdet).clamp(0.0, 1.0)  # [T]
        with torch.no_grad():
            _, logdet_z = torch.linalg.slogdet(eye + snr * (cov_z / energy_z))
            q_exc_t = (logdet_z / max_logdet).clamp(0.0, 1.0)  # [T]

        # 3. Per-column regularized canonical transmission k_tr(H_t, sg(Z_t))
        scale_h = cov_h.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(eps).view(T, 1, 1)
        scale_z = cov_z.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(eps).view(T, 1, 1)
        chol_h = torch.linalg.cholesky(cov_h + ridge * scale_h * eye)
        chol_z = torch.linalg.cholesky(cov_z + ridge * scale_z * eye)
        left_w = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
        canon = torch.linalg.solve_triangular(chol_z, left_w.transpose(1, 2), upper=False).transpose(1, 2)
        gram = torch.bmm(canon, canon.transpose(1, 2))
        _, logdet_tr = torch.linalg.slogdet(eye + snr * gram)
        k_tr_t = (logdet_tr / max_logdet).clamp(0.0, 1.0)  # [T]

        # 4. One-sided SADL free-energy supply bridge per column, averaged over T
        mincut_t = torch.minimum(k_exc_t, k_tr_t)  # [T]
        output_free_energy = (output_loss.float() / d0).detach()
        external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)  # scalar
        target_health_t = external_demand.pow(1.0 - alpha) * q_exc_t.pow(alpha)  # [T]

        gap_t = torch.relu(
            torch.log(target_health_t + eps) - torch.log(mincut_t + eps)
        )  # [T]
        bridge_loss = gap_t.square().mean()

        weighted_output = sadl_reg.output_weight * output_loss.float()
        weighted_bridge = sadl_reg.bridge_weight * bridge_loss
        loss = weighted_output + weighted_bridge

    return {
        "loss": loss,
        "sigreg_loss": output_loss.detach(),
        "spectral_penalty": bridge_loss.detach(),
        "mincut_capacity": mincut_t.mean().detach(),
        "target_capacity": target_health_t.mean().detach(),
        "bridge_active": (gap_t > 0).float().mean().detach(),
    }


def _apply_sadl(
    sadl_reg: nn.Module,
    h_ctx: torch.Tensor,
    z_ctx: torch.Tensor,
    pooling: str,
    ref_cache: dict[int, torch.Tensor],
    h_full: torch.Tensor | None = None,
    z_full: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute official SADL (SIGReg demand + Supply capacity bridge) on T-JEPA latents.

    `h` is the encoder trunk output (post-transformer `layernorm1`), shape [B, T, D].
    `z` is the encoder final output (post-fc `layernorm2`), shape [B, T, D].
    """
    def _run_one(h_3d: torch.Tensor, z_3d: torch.Tensor) -> dict[str, torch.Tensor]:
        B = h_3d.size(0)
        if B in ref_cache:
            sadl_reg._output_collapse_reference.copy_(ref_cache[B])
            sadl_reg._collapse_reference_valid = True
        else:
            sadl_reg._output_collapse_reference.fill_(float("nan"))
            sadl_reg._collapse_reference_valid = False
        out = sadl_reg(h_3d.float(), z_3d.float().transpose(0, 1))
        if B not in ref_cache:
            ref_cache[B] = sadl_reg._output_collapse_reference.detach().clone()
        return out

    if pooling == "tokens":
        return _run_one(h_ctx, z_ctx)
    elif pooling == "mean_pool":
        return _run_one(h_ctx.mean(dim=1, keepdim=True), z_ctx.mean(dim=1, keepdim=True))
    elif pooling == "both":
        out_tok = _run_one(h_ctx, z_ctx)
        out_pool = _run_one(h_ctx.mean(dim=1, keepdim=True), z_ctx.mean(dim=1, keepdim=True))
        return {k: 0.5 * (out_tok[k] + out_pool[k]) for k in out_tok}
    elif pooling == "full_mean_pool":
        assert h_full is not None and z_full is not None
        return _run_one(h_full.mean(dim=1, keepdim=True), z_full.mean(dim=1, keepdim=True))
    elif pooling == "full_tokens":
        assert h_full is not None and z_full is not None
        return _run_one(h_full, z_full)
    elif pooling == "full_per_col_batched":
        assert h_full is not None and z_full is not None
        return _per_column_batched_sadl(sadl_reg, h_full, z_full, ref_cache)
    elif pooling == "full_per_col":
        # Pure sample-to-sample SADL on sample-pooled [B, 1, D] + random fixed feature
        # columns [B, 1, D] (zero column-offset / mask-sampling contamination).
        assert h_full is not None and z_full is not None
        n_tok = h_full.size(1)
        col_indices = torch.randperm(n_tok, device=h_full.device)[:4].tolist()
        outs = [_run_one(h_full.mean(dim=1, keepdim=True), z_full.mean(dim=1, keepdim=True))]
        for c in col_indices:
            outs.append(_run_one(h_full[:, c : c + 1, :], z_full[:, c : c + 1, :]))
        return {k: sum(o[k] for o in outs) / len(outs) for k in outs[0]}
    elif pooling == "full_hybrid":
        # Full-view SIGReg across ALL columns [T, B, D] (sample-wise per column) +
        # pure sample-to-sample SADL supply/demand on pooled [B, 1, D] + 2 random columns.
        assert h_full is not None and z_full is not None
        out_pool = _run_one(h_full.mean(dim=1, keepdim=True), z_full.mean(dim=1, keepdim=True))
        n_tok = h_full.size(1)
        col_indices = torch.randperm(n_tok, device=h_full.device)[:2].tolist()
        outs = [out_pool] + [_run_one(h_full[:, c : c + 1, :], z_full[:, c : c + 1, :]) for c in col_indices]
        avg = {k: sum(o[k] for o in outs) / len(outs) for k in outs[0]}
        # Also apply SIGReg demand across all T columns simultaneously (pure sample-wise per col)
        all_col_sigreg = sadl_reg.output_regularizer(z_full.float().transpose(0, 1))
        avg["loss"] = avg["loss"] + sadl_reg.output_weight * all_col_sigreg
        avg["sigreg_loss"] = 0.5 * (avg["sigreg_loss"] + all_col_sigreg.detach())
        return avg
    else:
        raise ValueError(f"Unknown sadl_pooling: {pooling}")


def _sample_masks_gpu(
    batch_size: int,
    n_features: int,
    min_ctx: int,
    max_ctx: int,
    min_trgt: int,
    max_trgt: int,
    num_encs: int,
    num_preds: int,
    device: torch.device,
    rng: torch.Generator,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """GPU-vectorized exact equivalent of t-jepa/src/mask.py MaskCollator.

    Samples n_ctx in [min_ctx, max_ctx] and n_trgt in [min_trgt, max_trgt] with
    num_encs * n_ctx + n_trgt <= n_features, produces disjoint context masks
    and target masks disjoint from context (with intra-target overlap allowed).
    """
    while True:
        r_ctx = float(torch.rand(1, device=device, generator=rng).item())
        r_trgt = float(torch.rand(1, device=device, generator=rng).item())
        n_ctx = int(min_ctx + round((max_ctx - min_ctx) * r_ctx))
        n_trgt = int(min_trgt + round((max_trgt - min_trgt) * r_trgt))
        if num_encs * n_ctx + n_trgt <= n_features and n_ctx > 0 and n_trgt > 0:
            break

    perm = torch.argsort(torch.rand(batch_size, n_features, device=device, generator=rng), dim=1)
    masks_enc = [
        perm[:, e * n_ctx : (e + 1) * n_ctx].contiguous() for e in range(num_encs)
    ]
    rem = perm[:, num_encs * n_ctx :]
    rem_len = rem.size(1)
    masks_pred = []
    for _ in range(num_preds):
        sub_perm = torch.argsort(
            torch.rand(batch_size, rem_len, device=device, generator=rng), dim=1
        )[:, :n_trgt]
        masks_pred.append(torch.gather(rem, 1, sub_perm).contiguous())
    return masks_enc, masks_pred


def pretrain_tjepa(
    X_train_jepa: np.ndarray,
    num_features: list[int],
    cardinalities: list[tuple[int, int]],
    D: int,
    hp: TJEPAHyperparams,
    seed: int,
    device: torch.device,
    verbose: bool = False,
) -> dict[str, Any]:
    """Pretrain T-JEPA (optionally with SADL) strictly on unlabeled X_train_jepa."""
    set_all_seeds(seed)
    torch.set_float32_matmul_precision("high")

    context_encoder, target_encoder, predictors = build_tjepa_models(
        hp=hp,
        num_features=num_features,
        cardinalities=cardinalities,
        D=D,
        device=device,
        verbose=verbose,
    )
    encoder_params = count_trainable_params(context_encoder)
    predictor_params = count_trainable_params(predictors)

    # Capture H = post-transformer layernorm1 output without changing Encoder architecture
    captured_h: dict[str, torch.Tensor] = {}

    def _capture_h_hook(_module, _inp, output):
        captured_h["H"] = output

    hook_handle = context_encoder.encoder.layernorm1.register_forward_hook(_capture_h_hook)

    # Official SADL regularizer (CanonicalCapacityMatching + Demand Regularizer)
    sadl_reg = None
    ref_cache: dict[int, torch.Tensor] = {}
    if hp.use_sadl:
        if hp.sadl_demand_reg == "visreg":
            demand_reg = VISRegularizer(
                num_proj=hp.sadl_sigreg_num_proj, eps=hp.sadl_visreg_eps
            ).to(device)
        elif hp.sadl_demand_reg == "sigreg":
            demand_reg = SIGReg(
                knots=hp.sadl_sigreg_knots, num_proj=hp.sadl_sigreg_num_proj
            ).to(device)
        elif hp.sadl_demand_reg == "qq":
            demand_reg = GaussianQQRegularizer(
                num_proj=hp.sadl_sigreg_num_proj
            ).to(device)
        else:
            raise ValueError(f"Unknown sadl_demand_reg: {hp.sadl_demand_reg}")

        sadl_reg = CanonicalCapacityMatching(
            demand_reg,
            output_weight=hp.sadl_sigreg_weight,
            bridge_weight=hp.sadl_bridge_weight,
            ridge=hp.sadl_ridge,
            snr=hp.sadl_snr,
            mode=hp.sadl_mode,
            demand_alpha=hp.sadl_demand_alpha,
        ).to(device)

    min_ctx = max(1, round(D * hp.mask_min_ctx_share))
    max_ctx = max(min_ctx + 1, round(D * hp.mask_max_ctx_share))
    min_trgt = max(1, round(D * hp.mask_min_trgt_share))
    max_trgt = max(min_trgt + 1, round(D * hp.mask_max_trgt_share))

    X_gpu = torch.from_numpy(np.ascontiguousarray(X_train_jepa, dtype=np.float32)).to(device)
    n_samples = len(X_gpu)
    ipe = n_samples // hp.batch_size
    if ipe == 0:
        raise ValueError("Dataset smaller than batch_size; reduce batch_size.")

    batch_rng = torch.Generator(device=device)
    batch_rng.manual_seed(seed)
    mask_rng = torch.Generator(device=device)
    mask_rng.manual_seed(seed + 10_000)

    optimizer, scheduler, wd_scheduler = init_optim(
        context_encoder,
        predictors,
        ipe,
        hp.exp_start_lr,
        hp.exp_lr,
        hp.exp_warmup,
        hp.epochs,
        hp.exp_weight_decay,
        hp.exp_final_weight_decay,
        hp.exp_final_lr,
        hp.exp_ipe_scale,
        hp.exp_scheduler,
        hp.exp_weight_decay_scheduler,
    )
    total_steps = int(ipe * hp.epochs * hp.exp_ipe_scale)
    ema_start, ema_end = hp.model_ema_start, hp.model_ema_end

    loss_fn = nn.MSELoss()
    context_encoder.train()
    predictors.train()
    target_encoder.eval()
    context_params_list = [p.data for p in context_encoder.parameters()]
    target_params_list = [p.data for p in target_encoder.parameters()]

    amp_enabled = hp.use_amp_bf16 and device.type == "cuda"
    history = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    for epoch in range(hp.epochs):
        ep_jepa_loss = 0.0
        ep_sadl_total = 0.0
        ep_sigreg_loss = 0.0
        ep_bridge_loss = 0.0
        ep_mincut_k = 0.0
        ep_demand_q = 0.0
        ep_bridge_active = 0.0
        n_batches = 0

        perm_idx = torch.randperm(n_samples, device=device, generator=batch_rng)
        for b_idx in range(ipe):
            idx = perm_idx[b_idx * hp.batch_size : (b_idx + 1) * hp.batch_size]
            batch = X_gpu[idx]
            masks_enc, masks_pred = _sample_masks_gpu(
                batch_size=hp.batch_size,
                n_features=D,
                min_ctx=min_ctx,
                max_ctx=max_ctx,
                min_trgt=min_trgt,
                max_trgt=max_trgt,
                num_encs=hp.mask_num_encs,
                num_preds=hp.mask_num_preds,
                device=device,
                rng=mask_rng,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                with torch.no_grad():
                    h_target_full = target_encoder(batch)
                    h_target = apply_masks_from_idx(h_target_full, masks_pred)

                z_ctx = context_encoder(batch, masks_enc)
                h_ctx = captured_h["H"]

                z_pred = predictors(z_ctx, masks_enc, masks_pred)
                jepa_loss = loss_fn(z_pred.float(), h_target.float())

                h_full = None
                z_full = None
                if sadl_reg is not None and hp.sadl_pooling.startswith("full_"):
                    sb = hp.sadl_full_batch_size
                    full_batch = batch[:sb] if (sb > 0 and sb < len(batch)) else batch
                    z_full = context_encoder(full_batch, None)
                    h_full = captured_h["H"]

            if sadl_reg is not None:
                sadl_out = _apply_sadl(
                    sadl_reg=sadl_reg,
                    h_ctx=h_ctx,
                    z_ctx=z_ctx,
                    pooling=hp.sadl_pooling,
                    ref_cache=ref_cache,
                    h_full=h_full,
                    z_full=z_full,
                )
                total_loss = jepa_loss + sadl_out["loss"]
            else:
                sadl_out = None
                total_loss = jepa_loss

            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, step {step}: {total_loss.item()}"
                )

            total_loss.backward()
            if hp.exp_gradient_clipping > 0:
                torch.nn.utils.clip_grad_value_(
                    context_encoder.parameters(), hp.exp_gradient_clipping
                )
            optimizer.step()

            # Vectorized EMA update of target_encoder (exact math, zero Python loop overhead)
            m = ema_start + min(step, total_steps) * (ema_end - ema_start) / max(1, total_steps)
            with torch.no_grad():
                torch._foreach_mul_(target_params_list, m)
                torch._foreach_add_(target_params_list, context_params_list, alpha=1.0 - m)

            if scheduler is not None:
                scheduler.step()
            if wd_scheduler is not None:
                wd_scheduler.step()

            ep_jepa_loss += float(jepa_loss.detach().item())
            if sadl_out is not None:
                ep_sadl_total += float(sadl_out["loss"].detach().item())
                ep_sigreg_loss += float(sadl_out["sigreg_loss"].detach().item())
                ep_bridge_loss += float(sadl_out["spectral_penalty"].detach().item())
                ep_mincut_k += float(sadl_out["mincut_capacity"].detach().item())
                ep_demand_q += float(sadl_out["target_capacity"].detach().item())
                ep_bridge_active += float(sadl_out["bridge_active"].detach().item())
            n_batches += 1
            step += 1

        row = {
            "epoch": epoch + 1,
            "jepa_loss": ep_jepa_loss / n_batches,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if sadl_reg is not None:
            row.update(
                {
                    "sadl_total_loss": ep_sadl_total / n_batches,
                    "sigreg_loss": ep_sigreg_loss / n_batches,
                    "bridge_loss": ep_bridge_loss / n_batches,
                    "supply_k": ep_mincut_k / n_batches,
                    "demand_q": ep_demand_q / n_batches,
                    "bridge_active_frac": ep_bridge_active / n_batches,
                }
            )
        history.append(row)

    if device.type == "cuda":
        torch.cuda.synchronize()
    pretrain_time = time.perf_counter() - t0
    hook_handle.remove()

    return {
        "context_encoder": context_encoder,
        "target_encoder": target_encoder,
        "predictors": predictors,
        "encoder_params": encoder_params,
        "predictor_params": predictor_params,
        "pretrain_time_sec": float(pretrain_time),
        "history": history,
        "hparams": asdict(hp),
    }


@torch.inference_mode()
def extract_embeddings(
    encoder: Encoder,
    X_jepa: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Extract frozen [N, T, D] embeddings from a T-JEPA encoder (eval mode, unmasked)."""
    encoder.eval()
    encoder.to(device)
    chunks = []
    n = len(X_jepa)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(X_jepa[start : start + batch_size]).to(device)
        zb = encoder(xb)  # [B, D + n_cls_tokens, hidden_dim]
        chunks.append(zb.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)
