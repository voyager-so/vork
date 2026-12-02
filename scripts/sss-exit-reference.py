"""Reproduce the uncoated subsurface exit reference in path_witness.rs.

Run `python3 scripts/sss-exit-reference.py` with NumPy. Defaults use four
million paths, seed 71031, and batches of 50,000. The outputs are the scene-
linear RGB mean and the per-channel 95% Monte Carlo half-width.
"""
import argparse
import itertools

import numpy as np


def source_hit(position, direction):
    # The 5^3 cell-centred grid samples |x|+|y|+|z|-0.6 exactly on
    # each octant. Its world-space zero set is an octahedron of radius .51.
    relative = position - [0, 0, -0.65]
    near = np.zeros(len(position))
    far = np.full(len(position), np.inf)
    for signs in itertools.product((-1, 1), repeat=3):
        speed = (direction * signs).sum(axis=1)
        gap = 0.51 - (relative * signs).sum(axis=1)
        crossing = np.divide(gap, speed, out=np.zeros_like(speed), where=speed != 0)
        near = np.where(speed < 0, np.maximum(near, crossing), near)
        far = np.where(speed > 0, np.minimum(far, crossing), far)
        far[(speed == 0) & (gap < 0)] = -np.inf
    return near <= far


def cosine_down(rng, count):
    azimuth = rng.uniform(0, 2 * np.pi, count)
    radius = np.sqrt(rng.random(count))
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth),
                            -np.sqrt(1 - radius**2)))


def film_offsets(rng, shape):
    # Integrate the separable Blackman-Harris film density by quadrature, then
    # approximate its inverse CDF with 1024 equal-probability intervals.
    x = np.linspace(-1.5, 1.5, 32769)
    t = np.pi * x / 1.5
    density = 0.35875 + 0.48829*np.cos(t) + 0.14128*np.cos(2*t) + 0.01168*np.cos(3*t)
    cumulative = np.r_[0, np.cumsum(density[1:] + density[:-1])]
    quantiles = np.linspace(0, 1, 1025)
    offsets = np.interp(quantiles, cumulative / cumulative[-1], x)
    return np.interp(rng.random(shape), quantiles, offsets)


def walk(rng, count):
    # Ortho width 4 over 16 columns. Central 4x4 patch spans [-.5,.5]^2.
    extent = np.array([2.2, 1.75, 0.12])
    p = np.empty((count, 3))
    p[:, :2] = 0.25 * (rng.integers(4, size=(count, 2)) - 1.5 + film_offsets(rng, (count, 2)))
    p[:, 2] = extent[2]
    d = np.zeros_like(p)
    d[:, 2] = -1  # equal IOR, normal incidence
    # Forward van de Hulst relation: C=(1-s)(1-.139s)/(1+1.17s)
    # with s=sqrt(1-albedo) for isotropic scattering.
    s = min(np.roots([0.139, -(1.139 + 1.17 * 0.85), 1 - 0.85]))
    hits = 0
    while len(p):
        wall = np.divide(np.sign(d) * extent - p, d, out=np.full_like(p, np.inf), where=d != 0)
        axis = wall.argmin(axis=1)
        distance = wall.min(axis=1)
        flight = rng.exponential(0.3, len(p))
        p += d * np.minimum(distance, flight)[:, None]
        # The entire emitter is below the slab and inside its xy footprint.
        # Only bottom exits have any source in their outward hemisphere.
        bottom = (flight >= distance) & (axis == 2) & (d[:, 2] < 0)
        exits = p[bottom]
        outgoing = cosine_down(rng, len(exits))
        hits += np.count_nonzero(source_hit(exits, outgoing))
        survive = (flight < distance) & (rng.random(len(p)) < 1-s*s)
        p = p[survive]
        # Normalizing a spherical Gaussian samples an isotropic direction.
        d = rng.normal(size=p.shape)
        d /= np.linalg.norm(d, axis=1)[:, None]
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4000000)
    parser.add_argument("--seed", type=int, default=71031)
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0:
        parser.error("--samples must be positive and --seed must be nonnegative")
    rng = np.random.default_rng(args.seed)
    batch = 50000
    hits = sum(walk(rng, min(batch, args.samples - i)) for i in range(0, args.samples, batch))
    p_hit = hits / args.samples
    emission = np.array([20., 3., 1.])
    print("RGB", p_hit * emission)
    print("95% MC half-width", 1.96 * emission * np.sqrt(p_hit * (1-p_hit) / args.samples))
