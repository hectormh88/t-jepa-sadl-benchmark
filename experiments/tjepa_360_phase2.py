"""Phase 2 extension: 360-JEPA-inspired objectives on top of T-JEPA + SADL.

Imports all unmodified Phase 1 utilities from `experiments.tjepa_sadl` without
touching Phase 1 code or results.

Implemented mechanisms inspired by DeepCybo-PhysAI/360-JEPA (`train.py` & `configs/`):
  1. `ln_l1` (360-JEPA-C): Parameter-free `F.layer_norm` on teacher targets + L1 loss.
     Closes the learnable `layernorm2` scale-shrinkage loophole observed on sparse ALOI
     and resists heavy-tailed tabular outliers.
  2. `context_weight > 0` (360-JEPA visible supervision): Reuses the already-computed
     visible context tokens from `TransformerPredictor` (previously sliced off and
     discarded in `t-jepa/src/predictors.py:331`) and aligns them with the full-row
     EMA teacher representations.
  3. `patch_ce` (360-JEPA-P): Centered, sharpened prototype cross-entropy (iBOT/DINO
     style) with an auxiliary EMA prototype head + running logit center.
  4. `hybrid_l1_ce`: Combined `ln_l1` continuous loss + scaled `patch_ce` prototype loss.
  5. `predictor_lr_mult` & `grad_clip_mode="norm_all"`: Faster predictor learning rate
     and global L2 gradient norm clipping across encoder + predictor + aux head.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.tjepa_sadl import (
    CanonicalCapacityMatching,
    GaussianQQRegularizer,
    Predictors,
    SIGReg,
    TJEPAHyperparams,
    VISRegularizer,
    _apply_sadl,
    _sample_masks_gpu,
    apply_masks_from_idx,
    build_tjepa_models,
    count_trainable_params,
    extract_embeddings,
    set_all_seeds,
)
from src.utils.scheduler import CosineWDSchedule, WarmupCosineSchedule


@dataclass
class Phase2Hyperparams(TJEPAHyperparams):
    # 360-JEPA-inspired objective controls
    jepa_objective: str = "mse"  # "mse", "ln_l1", "patch_ce", "hybrid_l1_ce"
    context_weight: float = 0.0  # 0.0 = masked-only (Phase 1); 0.5 = 360-JEPA default

    # 360-JEPA-P (centered prototype cross-entropy)
    proto_num: int = 1024
    proto_hidden_mult: int = 2
    proto_center_momentum: float = 0.95
    proto_teacher_temp: float = 0.04
    proto_student_temp: float = 0.1
    proto_normalize_by_logk: bool = True  # keeps CE in ~[0, 1] scale alongside SADL
    proto_target_ln: bool = True  # parameter-free LN before target prototype head
    hybrid_ce_weight: float = 0.5  # weight on CE term in hybrid_l1_ce mode

    # 360-JEPA optimizer / clipping refinements
    predictor_lr_mult: float = 1.0  # 1.0 = Phase 1 equal LR; 2.0/5.0 = faster predictor
    grad_clip_mode: str = "value_enc"  # "value_enc" (Phase 1) or "norm_all" (360-JEPA)


def _predictor_forward_all(
    predictors: Predictors,
    z_ctx: torch.Tensor,
    masks_enc: list[torch.Tensor],
    masks_pred: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run T-JEPA's TransformerPredictor returning both (z_pred_hid, z_pred_vis).

    Mathematically identical to `TransformerPredictor.forward` for `z_pred_hid`, while
    also projecting the visible context tokens `x[:, :N_ctxt]` via `predictor_proj`.
    """
    tp = predictors.predictors
    B = len(z_ctx)
    x = tp.predictor_emb(z_ctx)

    x_pos_embed = tp.predictor_pos_embed.repeat(B, 1, 1)
    x_pos_embed = apply_masks_from_idx(x_pos_embed, masks_enc)
    x = x + x_pos_embed
    _, n_ctxt, _ = x.shape

    pos_embs = tp.predictor_pos_embed.repeat(B, 1, 1)
    pos_embs = apply_masks_from_idx(pos_embs, masks_pred)
    pred_tokens = tp.mask_token.repeat(pos_embs.size(0), pos_embs.size(1), 1)
    pred_tokens = pred_tokens + pos_embs

    x = x.repeat(len(masks_pred), 1, 1)
    x = torch.cat([x, pred_tokens], dim=1)
    x = tp.transformer(x)
    x = tp.predictor_norm(x)

    x_vis = x[:, :n_ctxt]
    x_hid = x[:, n_ctxt:]
    z_pred_vis = tp.predictor_proj(x_vis)
    z_pred_hid = tp.predictor_proj(x_hid)
    return z_pred_hid, z_pred_vis


def _build_prototype_head(hidden_dim: int, hidden_mult: int, n_prototypes: int) -> nn.Sequential:
    """360-JEPA-P style 2-layer GELU MLP prototype head (pretraining-only)."""
    mid_dim = hidden_dim * hidden_mult
    return nn.Sequential(
        nn.Linear(hidden_dim, mid_dim),
        nn.GELU(),
        nn.Linear(mid_dim, n_prototypes),
    )


def _init_phase2_optim(
    context_encoder: nn.Module,
    predictors: Predictors,
    proto_head: nn.Module | None,
    hp: Phase2Hyperparams,
    ipe: int,
):
    def _split_decay(module: nn.Module):
        decay, no_decay = [], []
        for n, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if ("bias" in n) or (len(p.shape) == 1):
                no_decay.append(p)
            else:
                decay.append(p)
        return decay, no_decay

    enc_decay, enc_nodecay = _split_decay(context_encoder)
    pred_decay, pred_nodecay = _split_decay(predictors.predictors)
    if proto_head is not None:
        aux_decay, aux_nodecay = _split_decay(proto_head)
        pred_decay.extend(aux_decay)
        pred_nodecay.extend(aux_nodecay)

    param_groups = [
        {"params": enc_decay, "lr_scale": 1.0},
        {"params": pred_decay, "lr_scale": float(hp.predictor_lr_mult)},
        {"params": enc_nodecay, "WD_exclude": True, "weight_decay": 0.0, "lr_scale": 1.0},
        {
            "params": pred_nodecay,
            "WD_exclude": True,
            "weight_decay": 0.0,
            "lr_scale": float(hp.predictor_lr_mult),
        },
    ]
    optimizer = torch.optim.AdamW(param_groups)
    # Initialize step-0 LR cleanly (respecting lr_scale if warmup starts at 0)
    scheduler = None
    if hp.exp_scheduler:
        scheduler = WarmupCosineSchedule(
            optimizer,
            warmup_steps=int(hp.exp_warmup * ipe),
            start_lr=hp.exp_start_lr,
            ref_lr=hp.exp_lr,
            final_lr=hp.exp_final_lr,
            T_max=int(hp.exp_ipe_scale * hp.epochs * ipe),
        )
    wd_scheduler = None
    if hp.exp_weight_decay_scheduler:
        wd_scheduler = CosineWDSchedule(
            optimizer,
            ref_wd=hp.exp_weight_decay,
            final_wd=hp.exp_final_weight_decay,
            T_max=int(hp.exp_ipe_scale * hp.epochs * ipe),
        )
    return optimizer, scheduler, wd_scheduler


def pretrain_tjepa_phase2(
    X_train_jepa: np.ndarray,
    num_features: list[int],
    cardinalities: list[tuple[int, int]],
    D: int,
    hp: Phase2Hyperparams,
    seed: int,
    device: torch.device,
    verbose: bool = False,
) -> dict[str, Any]:
    """Pretrain T-JEPA + SADL with 360-JEPA-inspired objectives on unlabeled X_train_jepa."""
    if hp.jepa_objective not in ("mse", "ln_l1", "patch_ce", "hybrid_l1_ce"):
        raise ValueError(f"Unknown jepa_objective: {hp.jepa_objective}")
    if hp.grad_clip_mode not in ("value_enc", "norm_all"):
        raise ValueError(f"Unknown grad_clip_mode: {hp.grad_clip_mode}")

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

    # Optional 360-JEPA-P prototype head (pretraining-only; discarded at inference)
    use_proto = hp.jepa_objective in ("patch_ce", "hybrid_l1_ce")
    proto_head: nn.Module | None = None
    target_proto_head: nn.Module | None = None
    proto_center: torch.Tensor | None = None
    proto_params = 0
    if use_proto:
        proto_head = _build_prototype_head(
            hp.model_dim_hidden, hp.proto_hidden_mult, hp.proto_num
        ).to(device)
        target_proto_head = copy.deepcopy(proto_head).eval()
        for p in target_proto_head.parameters():
            p.requires_grad = False
        proto_center = torch.zeros(hp.proto_num, device=device, dtype=torch.float32)
        proto_params = count_trainable_params(proto_head)

    # Capture H = post-transformer layernorm1 output without changing Encoder architecture
    captured_h: dict[str, torch.Tensor] = {}

    def _capture_h_hook(_module, _inp, output):
        captured_h["H"] = output

    hook_handle = context_encoder.encoder.layernorm1.register_forward_hook(_capture_h_hook)

    # Official SADL regularizer (identical to Phase 1)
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

    optimizer, scheduler, wd_scheduler = _init_phase2_optim(
        context_encoder=context_encoder,
        predictors=predictors,
        proto_head=proto_head,
        hp=hp,
        ipe=ipe,
    )
    total_steps = int(ipe * hp.epochs * hp.exp_ipe_scale)
    ema_start, ema_end = hp.model_ema_start, hp.model_ema_end

    context_encoder.train()
    predictors.train()
    target_encoder.eval()
    if proto_head is not None:
        proto_head.train()

    context_params_list = [p.data for p in context_encoder.parameters()]
    target_params_list = [p.data for p in target_encoder.parameters()]
    proto_ctx_params = [p.data for p in proto_head.parameters()] if proto_head is not None else []
    proto_tgt_params = (
        [p.data for p in target_proto_head.parameters()] if target_proto_head is not None else []
    )

    active_params = list(context_encoder.parameters()) + list(predictors.parameters())
    if proto_head is not None:
        active_params += list(proto_head.parameters())

    ce_norm_scale = (1.0 / math.log(hp.proto_num)) if hp.proto_normalize_by_logk else 1.0
    amp_enabled = hp.use_amp_bf16 and device.type == "cuda"
    history = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    hidden_dim = hp.model_dim_hidden
    for epoch in range(hp.epochs):
        ep_jepa_loss = 0.0
        ep_vis_loss = 0.0
        ep_proto_entropy = 0.0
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

                z_ctx = context_encoder(batch, masks_enc)
                h_ctx = captured_h["H"]

                if hp.context_weight > 0.0:
                    z_pred_hid, z_pred_vis = _predictor_forward_all(
                        predictors, z_ctx, masks_enc, masks_pred
                    )
                else:
                    z_pred_hid = predictors(z_ctx, masks_enc, masks_pred)
                    z_pred_vis = None

                # Compute JEPA prediction loss in float32 for precision
                h_tgt_full_f = h_target_full.float()
                if hp.jepa_objective in ("ln_l1", "hybrid_l1_ce"):
                    h_tgt_ln_full = F.layer_norm(h_tgt_full_f, (hidden_dim,))
                    h_tgt_hid_ln = apply_masks_from_idx(h_tgt_ln_full, masks_pred)
                    cont_hid_loss = F.l1_loss(z_pred_hid.float(), h_tgt_hid_ln)
                    if hp.context_weight > 0.0 and z_pred_vis is not None:
                        h_tgt_vis_ln = apply_masks_from_idx(h_tgt_ln_full, masks_enc).repeat(
                            len(masks_pred), 1, 1
                        )
                        cont_vis_loss = F.l1_loss(z_pred_vis.float(), h_tgt_vis_ln)
                    else:
                        cont_vis_loss = torch.zeros((), device=device)
                elif hp.jepa_objective == "mse":
                    h_tgt_hid = apply_masks_from_idx(h_tgt_full_f, masks_pred)
                    cont_hid_loss = F.mse_loss(z_pred_hid.float(), h_tgt_hid)
                    if hp.context_weight > 0.0 and z_pred_vis is not None:
                        h_tgt_vis = apply_masks_from_idx(h_tgt_full_f, masks_enc).repeat(
                            len(masks_pred), 1, 1
                        )
                        cont_vis_loss = F.mse_loss(z_pred_vis.float(), h_tgt_vis)
                    else:
                        cont_vis_loss = torch.zeros((), device=device)
                else:
                    cont_hid_loss = torch.zeros((), device=device)
                    cont_vis_loss = torch.zeros((), device=device)

                proto_hid_loss = torch.zeros((), device=device)
                proto_vis_loss = torch.zeros((), device=device)
                batch_proto_ent = 0.0
                if use_proto:
                    assert proto_head is not None and target_proto_head is not None
                    assert proto_center is not None
                    with torch.no_grad():
                        t_in = (
                            F.layer_norm(h_tgt_full_f, (hidden_dim,))
                            if hp.proto_target_ln
                            else h_tgt_full_f
                        )
                        t_logits_full = target_proto_head(t_in.to(h_target_full.dtype)).float()
                        batch_mean = t_logits_full.mean(dim=(0, 1))
                        proto_center.lerp_(batch_mean, 1.0 - hp.proto_center_momentum)

                        t_logits_hid = apply_masks_from_idx(t_logits_full, masks_pred)
                        q_hid = (
                            (t_logits_hid - proto_center) / hp.proto_teacher_temp
                        ).softmax(dim=-1)
                        # Monitor teacher prototype marginal entropy (detect prototype collapse)
                        q_marg = q_hid.mean(dim=(0, 1)).clamp_min(1e-12)
                        batch_proto_ent = float(
                            (-(q_marg * q_marg.log()).sum() / math.log(hp.proto_num)).item()
                        )

                    s_logits_hid = proto_head(z_pred_hid).float()
                    proto_hid_loss = (
                        -(q_hid * (s_logits_hid / hp.proto_student_temp).log_softmax(dim=-1))
                        .sum(dim=-1)
                        .mean()
                        * ce_norm_scale
                    )
                    if hp.context_weight > 0.0 and z_pred_vis is not None:
                        with torch.no_grad():
                            t_logits_vis = apply_masks_from_idx(
                                t_logits_full, masks_enc
                            ).repeat(len(masks_pred), 1, 1)
                            q_vis = (
                                (t_logits_vis - proto_center) / hp.proto_teacher_temp
                            ).softmax(dim=-1)
                        s_logits_vis = proto_head(z_pred_vis).float()
                        proto_vis_loss = (
                            -(
                                q_vis
                                * (s_logits_vis / hp.proto_student_temp).log_softmax(dim=-1)
                            )
                            .sum(dim=-1)
                            .mean()
                            * ce_norm_scale
                        )

                if hp.jepa_objective in ("mse", "ln_l1"):
                    jepa_loss = cont_hid_loss + hp.context_weight * cont_vis_loss
                    vis_log_val = float(cont_vis_loss.detach().item())
                elif hp.jepa_objective == "patch_ce":
                    jepa_loss = proto_hid_loss + hp.context_weight * proto_vis_loss
                    vis_log_val = float(proto_vis_loss.detach().item())
                else:  # hybrid_l1_ce
                    jepa_loss = (
                        cont_hid_loss
                        + hp.context_weight * cont_vis_loss
                        + hp.hybrid_ce_weight
                        * (proto_hid_loss + hp.context_weight * proto_vis_loss)
                    )
                    vis_log_val = float(
                        (cont_vis_loss + hp.hybrid_ce_weight * proto_vis_loss).detach().item()
                    )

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
                if hp.grad_clip_mode == "norm_all":
                    torch.nn.utils.clip_grad_norm_(active_params, hp.exp_gradient_clipping)
                else:
                    torch.nn.utils.clip_grad_value_(
                        context_encoder.parameters(), hp.exp_gradient_clipping
                    )
            optimizer.step()

            # Vectorized EMA update of target_encoder (and target_proto_head if enabled)
            m = ema_start + min(step, total_steps) * (ema_end - ema_start) / max(1, total_steps)
            with torch.no_grad():
                torch._foreach_mul_(target_params_list, m)
                torch._foreach_add_(target_params_list, context_params_list, alpha=1.0 - m)
                if use_proto:
                    torch._foreach_mul_(proto_tgt_params, m)
                    torch._foreach_add_(proto_tgt_params, proto_ctx_params, alpha=1.0 - m)

            if scheduler is not None:
                new_lr = scheduler.step()
                if hp.predictor_lr_mult != 1.0:
                    for group in optimizer.param_groups:
                        group["lr"] = new_lr * group.get("lr_scale", 1.0)
            if wd_scheduler is not None:
                wd_scheduler.step()

            ep_jepa_loss += float(jepa_loss.detach().item())
            ep_vis_loss += vis_log_val
            ep_proto_entropy += batch_proto_ent
            if sadl_out is not None:
                ep_sadl_total += float(sadl_out["loss"].detach().item())
                ep_sigreg_loss += float(sadl_out["sigreg_loss"].detach().item())
                ep_bridge_loss += float(sadl_out["spectral_penalty"].detach().item())
                ep_mincut_k += float(sadl_out["mincut_capacity"].detach().item())
                ep_demand_q += float(sadl_out["target_capacity"].detach().item())
                ep_bridge_active += float(sadl_out["bridge_active"].detach().item())
            n_batches += 1
            step += 1

        row: dict[str, Any] = {
            "epoch": epoch + 1,
            "jepa_loss": ep_jepa_loss / n_batches,
            "vis_loss": ep_vis_loss / n_batches,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "pred_lr": float(optimizer.param_groups[1]["lr"]),
        }
        if use_proto:
            row["proto_norm_entropy"] = ep_proto_entropy / n_batches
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
        "proto_params": proto_params,
        "pretrain_time_sec": float(pretrain_time),
        "history": history,
        "hparams": asdict(hp),
    }


__all__ = [
    "Phase2Hyperparams",
    "pretrain_tjepa_phase2",
    "extract_embeddings",
]
