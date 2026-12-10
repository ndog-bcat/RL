"""Train and evaluate forward dynamics models with multi-step rollout loss."""
import argparse
from datetime import datetime
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import (
    RolloutSequences,
    feature_names,
    features,
    load_dataset,
    make_rollout_sequences,
    make_samples,
    rollout_refs,
    split_sessions,
)
from .models import ResidualMLP, ResidualMLPDynamics, RidgeDynamicsModel, StandardScaler
from .relative_coordinates import LEGACY, REPRESENTATION, TRANSITION_REPRESENTATION, normalize_blocks, torch_features


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rollout_batch_loss(
    model: ResidualMLP,
    seq_states: torch.Tensor,
    seq_actions: torch.Tensor,
    seq_prev_dt: torch.Tensor,
    seq_vel_age: torch.Tensor,
    seq_next_dt: torch.Tensor,
    seq_geom: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    t_scale: torch.Tensor,
    history: int,
    horizon: int,
    loss_fn: nn.Module,
    gamma: float = 0.9,
    representation: str = LEGACY,
    pixel_scales: torch.Tensor | None = None,
    context: torch.Tensor | None = None,
    supervision_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Unroll model for `horizon` steps feeding predicted states back into history."""
    hist_states = seq_states[:, :history, :]  # (B, H_hist, 4)
    total_loss = torch.zeros((), device=seq_states.device)
    weight_sum = 0.0
    final_pos_sq = torch.zeros((), device=seq_states.device)

    for k in range(horizon):
        dt_k = seq_next_dt[:, k : k + 1]
        raw_x = torch_features(hist_states, seq_actions[:, k:k+history],
            seq_prev_dt[:, k:k+history], seq_vel_age[:, k:k+history],
            dt_k, seq_geom, representation,context[:,k:k+history] if context is not None else None)
        x_norm = (raw_x - mean_t) / std_t

        pred_rate = model(x_norm) * t_scale
        pred_next = hist_states[:, -1, :] + dt_k * pred_rate
        gt_next = seq_states[:, history + k, :]

        step_scale = t_scale * torch.clamp(dt_k, min=1e-3)
        norm_err = (pred_next - gt_next) / step_scale
        w = gamma ** k
        if supervision_mask is None:
            step_loss=loss_fn(norm_err,torch.zeros_like(norm_err))
        else:
            valid=supervision_mask[:,history+k]
            row_loss=torch.nn.functional.smooth_l1_loss(norm_err,torch.zeros_like(norm_err),
                beta=loss_fn.beta,reduction='none').mean(dim=1)
            step_loss=(row_loss*valid).sum()/valid.sum().clamp(min=1)
        total_loss = total_loss + w * step_loss
        weight_sum += w

        if k == horizon - 1:
            pos_err = pred_next[:, :2] - gt_next[:, :2]
            if pixel_scales is not None:
                pos_err = pos_err * pixel_scales[:,None]
            if supervision_mask is not None:
                valid=supervision_mask[:,history+k]
                final_pos_sq=((pos_err**2).mean(dim=1)*valid).sum()/valid.sum().clamp(min=1)
            else:final_pos_sq = torch.mean(pos_err ** 2)

        hist_states = torch.cat([hist_states[:, 1:, :], pred_next.unsqueeze(1)], dim=1)

    return total_loss / weight_sum, float(torch.sqrt(final_pos_sq).item())


def train_single_mlp(
    train_seq: RolloutSequences,
    val_seq: RolloutSequences,
    target_scale: np.ndarray,
    scaler: StandardScaler,
    history: int,
    rollout_horizon: int,
    hidden_dim: int,
    depth: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    representation: str = LEGACY,
    val_pixel_scales: np.ndarray | None = None,
) -> tuple[ResidualMLP, list[dict]]:
    set_seed(seed)
    in_dim = len(feature_names(history,representation))
    ds = TensorDataset(
        torch.from_numpy(train_seq.states),
        torch.from_numpy(train_seq.actions),
        torch.from_numpy(train_seq.prev_dt),
        torch.from_numpy(train_seq.vel_age),
        torch.from_numpy(train_seq.next_dt),
        torch.from_numpy(train_seq.geometry),
        torch.from_numpy(train_seq.context),torch.from_numpy(train_seq.mask),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = ResidualMLP(in_dim=in_dim, hidden_dim=hidden_dim, depth=depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    mean_t = torch.from_numpy(scaler.mean).to(device)
    std_t = torch.from_numpy(scaler.std).to(device)
    t_scale = torch.from_numpy(target_scale).to(device)

    v_tensors = [
        torch.from_numpy(arr).to(device)
        for arr in (
            val_seq.states,
            val_seq.actions,
            val_seq.prev_dt,
            val_seq.vel_age,
            val_seq.next_dt,
            val_seq.geometry,
        )
    ]

    best_val_rmse = float("inf")
    best_weights = None
    history_log = []
    training_started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        # Curriculum: warm up with 1-step for first 25 epochs, then full multi-step rollout
        active_horizon = 1 if epoch <= 25 else rollout_horizon
        for b_st, b_ac, b_pdt, b_vage, b_ndt, b_geom,b_context,b_mask in loader:
            b_st, b_ac, b_pdt, b_vage, b_ndt, b_geom = (
                b_st.to(device),
                b_ac.to(device),
                b_pdt.to(device),
                b_vage.to(device),
                b_ndt.to(device),
                b_geom.to(device),
            )
            loss, _ = rollout_batch_loss(
                model,
                b_st,
                b_ac,
                b_pdt,
                b_vage,
                b_ndt,
                b_geom,
                mean_t,
                std_t,
                t_scale,
                history=history,
                horizon=active_horizon,
                loss_fn=loss_fn,
                representation=representation,
                context=b_context.to(device),supervision_mask=b_mask.to(device),
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(b_st)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss_t, val_h_rmse = rollout_batch_loss(
                model,
                *v_tensors,
                mean_t,
                std_t,
                t_scale,
                history=history,
                horizon=rollout_horizon,
                loss_fn=loss_fn,
                representation=representation,
                context=torch.from_numpy(val_seq.context).to(device),
                supervision_mask=torch.from_numpy(val_seq.mask).to(device),
                pixel_scales=(torch.as_tensor(val_pixel_scales,device=device)
                              if val_pixel_scales is not None else None),
            )
            val_loss = float(val_loss_t.item())

        if val_h_rmse < best_val_rmse:
            best_val_rmse = val_h_rmse
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            history_log.append({
                "epoch": epoch,
                "active_horizon": active_horizon,
                "train_loss": total_loss / len(train_seq.states),
                "val_loss": val_loss,
                f"val_{rollout_horizon}step_final_rmse_px": val_h_rmse,
            })
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            elapsed = time.perf_counter()-training_started
            remaining = elapsed/epoch*(epochs-epoch)
            print(f'  Epoch {epoch}/{epochs} | train_loss={total_loss/len(train_seq.states):.4f} | '
                  f'val_loss={val_loss:.4f} | val_final={val_h_rmse:.2f}px | '
                  f'elapsed={elapsed/60:.1f}min | ETA={remaining/60:.1f}min', flush=True)

    model.load_state_dict(best_weights)
    model.eval()
    return model, history_log


def evaluate_one_step(model, samples) -> dict:
    pred = model.predict_next(samples.x, samples.state, samples.dt)
    err = pred - samples.next_state
    scales = np.asarray([b.length_scale_px for b,_ in samples.refs])
    err = err * scales[:,None]
    return {
        "pos_rmse_px": float(np.sqrt(np.mean(err[:, :2] ** 2))),
        "pos_mae_px": float(np.mean(np.linalg.norm(err[:, :2], axis=1))),
        "vel_rmse_px_s": float(np.sqrt(np.mean(err[:, 2:] ** 2))),
    }


def evaluate_rollout(model, samples, horizon: int, history: int) -> tuple[dict, list[tuple[np.ndarray, np.ndarray]]]:
    refs = rollout_refs(samples, horizon=horizon)
    if not refs:
        return {"count": 0, "final_pos_rmse_px": None, "mean_pos_rmse_px": None}, []

    step_sq_errors = []
    final_sq_errors = []
    trajectories = []

    for block, start_i in refs:
        prev_dt = np.r_[0.0, np.diff(block.times)]
        hist_states = block.states[start_i - history + 1 : start_i + 1].copy()
        gt_traj = [block.states[start_i].copy()]
        pred_traj = [block.states[start_i].copy()]

        for k in range(horizon):
            idx = start_i + k
            sl = slice(idx - history + 1, idx + 1)
            delta = float(block.times[idx + 1] - block.times[idx])
            feat = features(
                hist_states,
                block.actions[sl],
                prev_dt[sl],
                block.velocity_age[sl],
                delta,
                block.geometry,
                block.representation,
                block.command_context[sl] if block.command_context is not None else None,
            )[None, :]
            next_pred = model.predict_next(feat, hist_states[-1][None, :], np.array([delta], dtype=np.float32))[0]
            gt_next = block.states[idx + 1]
            if block.supervision_mask is None or block.supervision_mask[idx+1]:
                step_sq_errors.append(np.mean(((next_pred[:2] - gt_next[:2])*block.length_scale_px) ** 2))
            gt_traj.append(gt_next.copy())
            pred_traj.append(next_pred.copy())
            hist_states = np.vstack([hist_states[1:], next_pred])

        if block.supervision_mask is None or block.supervision_mask[start_i+horizon]:
            final_sq_errors.append(np.mean(((pred_traj[-1][:2] - gt_traj[-1][:2])*block.length_scale_px) ** 2))
        trajectories.append((np.asarray(gt_traj)*block.length_scale_px, np.asarray(pred_traj)*block.length_scale_px))

    return {
        "count": len(refs),
        "scored_target_count": len(step_sq_errors),
        "scored_endpoint_count": len(final_sq_errors),
        "mean_pos_rmse_px": float(np.sqrt(np.mean(step_sq_errors))),
        "final_pos_rmse_px": float(np.sqrt(np.mean(final_sq_errors))),
    }, trajectories


def save_rollout_plot(out_path: Path, gt_mlp_trajs: list, ridge_trajs: list, horizon: int) -> None:
    n_plots = min(6, len(gt_mlp_trajs))
    if n_plots == 0:
        return
    indices = np.linspace(0, len(gt_mlp_trajs) - 1, n_plots, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    for ax_idx, traj_idx in enumerate(indices):
        ax = axes[ax_idx]
        gt, mlp_p = gt_mlp_trajs[traj_idx]
        _, ridge_p = ridge_trajs[traj_idx]
        ax.plot(gt[:, 0], gt[:, 1], "k-o", markersize=4, linewidth=2, label="Ground Truth")
        ax.plot(mlp_p[:, 0], mlp_p[:, 1], "b--s", markersize=4, linewidth=1.8, label="Residual MLP (Multi-step)")
        ax.plot(ridge_p[:, 0], ridge_p[:, 1], "r:^", markersize=4, linewidth=1.4, label="Ridge Linear")
        ax.scatter([gt[0, 0]], [gt[0, 1]], color="green", s=60, zorder=5, label="Start")
        ax.set_title(f"Val Rollout #{traj_idx} ({horizon} steps)")
        ax.set_xlabel("toy_x (px)")
        ax.set_ylabel("toy_y (px)")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(fontsize=8)
    for j in range(n_plots, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cat-toy forward dynamics model with rollout loss")
    parser.add_argument("--dataset", default="datasets/dynamics/train_sets/transition_context_v3")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--history", type=int, default=5)
    parser.add_argument("--rollout-horizon", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--representation',choices=(REPRESENTATION,TRANSITION_REPRESENTATION,LEGACY),default=TRANSITION_REPRESENTATION)
    parser.add_argument('--validation-sessions',nargs='+',default=None)
    parser.add_argument('--prepare-only',action='store_true',help='Validate inputs and save preparation report without training')
    alignment=parser.add_mutually_exclusive_group()
    alignment.add_argument('--action-lag',type=float,default=0.,help='Effective action-to-image alignment lag in seconds')
    alignment.add_argument('--alignment-report',type=Path,help='Training-only delay selection report')
    args = parser.parse_args()

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path("runs/dynamics/train") / run_name
    if args.history < 1 or args.rollout_horizon < 1 or args.epochs < 1 or args.ensemble_size < 1:
        parser.error('history, rollout-horizon, epochs and ensemble-size must be positive')
    if run_dir.exists():
        parser.error(f'Run already exists: {run_dir}; choose a different run-name')

    alignment_report=None
    if args.alignment_report:
        alignment_report=json.loads(args.alignment_report.read_text())
        if Path(alignment_report['dataset']).resolve()!=Path(args.dataset).resolve():
            parser.error('Alignment report belongs to a different dataset')
        args.action_lag=float(alignment_report['selected_action_lag_s'])
        if not args.validation_sessions:
            args.validation_sessions=alignment_report['validation_sessions_excluded']
        if set(args.validation_sessions)!=set(alignment_report['validation_sessions_excluded']):
            parser.error('Keep the validation sessions excluded from delay selection')
    if not np.isfinite(args.action_lag) or not 0<=args.action_lag<=1:
        parser.error('action-lag must be finite and in 0..1 seconds')
    if args.representation==TRANSITION_REPRESENTATION:
        if args.action_lag:parser.error('Transition-context experiment uses action-lag 0 to isolate data reconstruction')
        from .transition_data import load_transition_dataset
        blocks,reports=load_transition_dataset(args.dataset)
    else:blocks, reports = load_dataset(args.dataset,action_lag_s=args.action_lag)
    if args.representation in (REPRESENTATION,TRANSITION_REPRESENTATION):
        blocks = normalize_blocks(blocks)
        if args.representation==TRANSITION_REPRESENTATION:
            from dataclasses import replace
            blocks=[replace(b,representation=TRANSITION_REPRESENTATION) for b in blocks]
    train_blocks, val_blocks = split_sessions(blocks,args.validation_sessions)
    if alignment_report and set(alignment_report['train_sessions'])!={b.session for b in train_blocks}:
        parser.error('Training sessions differ from alignment report; estimate alignment again')
    train_samples = make_samples(train_blocks, history=args.history)
    val_samples = make_samples(val_blocks, history=args.history)
    train_seq = make_rollout_sequences(train_blocks, history=args.history, horizon=args.rollout_horizon)
    val_seq = make_rollout_sequences(val_blocks, history=args.history, horizon=args.rollout_horizon)
    val_pixel_scales = np.asarray([b.length_scale_px for b,_ in rollout_refs(val_samples,args.rollout_horizon)],dtype=np.float32)
    if args.representation in (REPRESENTATION,TRANSITION_REPRESENTATION):
        # Spatial features already share the pivot-derived length unit. Never
        # divide static geometry by the tiny between-session measurement noise.
        scaler = StandardScaler(np.zeros(train_samples.x.shape[1],np.float32),
                                np.ones(train_samples.x.shape[1],np.float32))
    else:
        scaler = StandardScaler.fit(train_samples.x)
    preparation = dict(representation=args.representation,action_lag_s=args.action_lag,
        supervision_policy=('Mask ambiguous command-application targets; preserve observed transition histories'
            if args.representation==TRANSITION_REPRESENTATION else 'Strict continuous observations'),
        alignment_report=str(args.alignment_report) if args.alignment_report else None,
        coordinate_unit='mean_of_six_pivot_pair_distances' if args.representation!=LEGACY else 'pixels',
        metric_unit='pixels', feature_names=feature_names(args.history,args.representation),
        input_dimension=int(train_samples.x.shape[1]),
        input_scaling='identity_after_geometric_normalization' if args.representation!=LEGACY else 'training_standardization',
        train_sessions=sorted({b.session for b in train_blocks}),
        validation_sessions=sorted({b.session for b in val_blocks}),
        length_scale_px={b.session:b.length_scale_px for b in blocks},
        train_transitions=len(train_samples.x),val_transitions=len(val_samples.x),
        train_sequences=len(train_seq.states),val_sequences=len(val_seq.states),dataset_reports=reports)
    run_dir.mkdir(parents=True,exist_ok=False)
    (run_dir/'preparation.json').write_text(json.dumps(preparation,indent=2),encoding='utf-8')
    if args.prepare_only:
        print(json.dumps(preparation,indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | History: {args.history} | Train 1-step: {len(train_samples.x)} | "
        f"Train {args.rollout_horizon}-step seqs: {len(train_seq.states)} | Val 1-step: {len(val_samples.x)} | "
        f"Representation: {args.representation} | Inputs: {train_samples.x.shape[1]} | Action lag: {args.action_lag:.3f}s", flush=True
    )

    print('Evaluating Ridge baseline...',flush=True)
    ridge = RidgeDynamicsModel(alpha=args.ridge_alpha).fit(
        train_samples.x, train_samples.state, train_samples.next_state, train_samples.dt, scaler=scaler
    )
    ridge_1step = evaluate_one_step(ridge, val_samples)
    ridge_5step, _ = evaluate_rollout(ridge, val_samples, horizon=5, history=args.history)
    ridge_10step, ridge_10_trajs = evaluate_rollout(ridge, val_samples, horizon=10, history=args.history)

    train_rate = (train_samples.next_state - train_samples.state) / np.maximum(train_samples.dt[:, None], 1e-3)
    target_scale = np.maximum(train_rate.std(axis=0), 1e-3).astype(np.float32)

    members = []
    train_logs = []
    for m_idx in range(args.ensemble_size):
        print(f'Training MLP member {m_idx+1}/{args.ensemble_size} ({args.epochs} epochs)',flush=True)
        model, log = train_single_mlp(
            train_seq=train_seq,
            val_seq=val_seq,
            target_scale=target_scale,
            scaler=scaler,
            history=args.history,
            rollout_horizon=args.rollout_horizon,
            hidden_dim=args.hidden_dim,
            depth=args.depth,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed + m_idx * 101,
            device=device,
            representation=args.representation,
            val_pixel_scales=val_pixel_scales,
        )
        members.append(model)
        train_logs.append(log)

    print('Evaluating MLP ensemble...',flush=True)
    mlp_ensemble = ResidualMLPDynamics(members, scaler=scaler, target_scale=target_scale, device=device)
    mlp_1step = evaluate_one_step(mlp_ensemble, val_samples)
    mlp_5step, _ = evaluate_rollout(mlp_ensemble, val_samples, horizon=5, history=args.history)
    mlp_10step, mlp_10_trajs = evaluate_rollout(mlp_ensemble, val_samples, horizon=10, history=args.history)

    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    (run_dir / "scaler.json").write_text(
        json.dumps(
            {
                "feature_names": feature_names(args.history,args.representation),
                "preprocessing": preparation,
                "scaler": scaler.to_dict(),
                "target_scale": target_scale.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.save(
        {
            "state_dicts": [m.cpu().state_dict() for m in members],
            "in_dim": int(train_samples.x.shape[1]),
            "hidden_dim": args.hidden_dim,
            "depth": args.depth,
            "history": args.history,
            "target_scale": target_scale,
            "scaler": scaler.to_dict(),
            "representation": args.representation,
            "preprocessing": preparation,
        },
        run_dir / "best_model.pt",
    )

    metrics = {
        "dataset_reports": reports,
        "train_transitions": int(len(train_samples.x)),
        "train_rollout_sequences": int(len(train_seq.states)),
        "val_transitions": int(len(val_samples.x)),
        "ridge_baseline": {
            "one_step": ridge_1step,
            "rollout_5": ridge_5step,
            "rollout_10": ridge_10step,
        },
        "residual_mlp_ensemble": {
            "one_step": mlp_1step,
            "rollout_5": mlp_5step,
            "rollout_10": mlp_10step,
        },
        "train_logs": train_logs,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_rollout_plot(run_dir / "rollout_comparison.png", mlp_10_trajs, ridge_10_trajs, horizon=10)

    print(f"\n=== Validation Results ({args.representation}; errors in pixels) ===")
    print(f"[Ridge Linear]  1-step Pos RMSE: {ridge_1step['pos_rmse_px']:.2f} px | 5-step RMSE: {ridge_5step['mean_pos_rmse_px']:.2f} px | 10-step RMSE: {ridge_10step['mean_pos_rmse_px']:.2f} px")
    print(f"[Residual MLP]  1-step Pos RMSE: {mlp_1step['pos_rmse_px']:.2f} px | 5-step RMSE: {mlp_5step['mean_pos_rmse_px']:.2f} px | 10-step RMSE: {mlp_10step['mean_pos_rmse_px']:.2f} px")
    print(f"Saved artifacts to: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
