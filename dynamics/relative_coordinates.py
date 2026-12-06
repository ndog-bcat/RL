"""Pivot-relative features in units of the mean of six pivot-pair distances."""
from dataclasses import replace

import numpy as np

REPRESENTATION = 'pivot_relative_v1'
TRANSITION_REPRESENTATION = 'pivot_transition_v1'
LEGACY = 'legacy'


def pivot_length(geometry):
    g = np.asarray(geometry, dtype=float)
    if g.shape != (9,) or not np.isfinite(g).all() or g[8] != 1:
        raise ValueError('Four valid pivots are required for pivot-relative dynamics')
    p = g[:8].reshape(4, 2)
    distances = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    length = float(distances[np.triu_indices(4, 1)].mean())
    if length <= 1e-6 or np.min(distances[np.triu_indices(4, 1)]) <= 1e-6:
        raise ValueError('Pivot geometry is degenerate')
    return length


def normalize_blocks(blocks):
    """Return copies; original image-plane observations remain untouched."""
    normalized = []
    for block in blocks:
        if block.representation != LEGACY:
            raise ValueError('Trajectory is already normalized')
        length = pivot_length(block.geometry)
        g = block.geometry.copy()
        g[:8] /= length
        normalized.append(replace(block, states=block.states / length,
            geometry=g, length_scale_px=length, representation=REPRESENTATION))
    return normalized


def torch_features(states, actions, previous_dt, velocity_age, dt, geometry, representation,context=None):
    """Same layout as dataset.features, retaining gradients through rollout states."""
    import torch
    exo = torch.stack((actions, previous_dt, velocity_age), dim=-1)
    if representation in (REPRESENTATION,TRANSITION_REPRESENTATION):
        pivots = geometry[:, :8].reshape(-1, 4, 2)
        relative = states[:, :, None, :2] - pivots[:, None, :, :]
        motion = torch.cat((relative.flatten(2), states[:, :, 2:]), dim=-1)
        centered = pivots-pivots.mean(dim=1,keepdim=True)
        geometry = torch.cat((centered.flatten(1),geometry[:,8:]),dim=-1)
    elif representation == LEGACY:
        motion = states
    else:
        raise ValueError(f'Unknown representation: {representation}')
    rows=torch.cat((motion,exo),dim=-1)
    if representation==TRANSITION_REPRESENTATION:
        if context is None:raise ValueError('Transition representation requires command context')
        rows=torch.cat((rows,context),dim=-1)
    return torch.cat((rows.flatten(1), dt, geometry), dim=-1)
