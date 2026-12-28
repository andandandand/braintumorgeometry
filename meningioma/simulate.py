"""Synthetic 3D meningioma experiment. Units are mm and years, array order ZYX."""
from functools import lru_cache

import numpy as np
from scipy.fft import dct, dstn, idstn
from scipy.special import expit


def initial_field(h=1.0, radii=(7, 9, 11)):
    """Smooth half ellipsoid in a 24 x 48 x 48 mm box with the dura at z=0."""
    n = round(24 / h)
    if not np.isclose(n * h, 24) or n < 2:
        raise ValueError("spacing must evenly divide the 24 mm depth")
    z = (np.arange(n) + 0.5) * h
    lateral = (np.arange(2 * n) + 0.5 - n) * h
    z, y, x = np.meshgrid(z, lateral, lateral, indexing="ij", sparse=True)
    rz, ry, rx = radii
    radius = np.sqrt((z / rz)**2 + (y / ry)**2 + (x / rx)**2)
    return expit((1 - radius) / 0.065)


@lru_cache(maxsize=3)
def _inverse_laplacian(shape, h):
    """Inverse eigenvalues of the cell-centred negative Laplacian."""
    nz, ny, nx = shape
    # DCT-IV in z (Neumann, Dirichlet), DST-II in y and x (Dirichlet).
    def modes(n, start):
        return (2 / h * np.sin(np.pi * (np.arange(n) + start) / (2 * n)))**2

    return 1 / (modes(nz, 0.5)[:, None, None] + modes(ny, 1)[None, :, None]
                + modes(nx, 1)[None, None, :])


def velocity(source, h):
    """Solve -Laplacian(p) = source and return face velocities -grad(p)."""
    coeff = dstn(dct(source, type=4, axis=0, norm="ortho"), axes=(1, 2), norm="ortho")
    coeff *= _inverse_laplacian(source.shape, h)
    p = dct(idstn(coeff, axes=(1, 2), norm="ortho"), type=4, axis=0, norm="ortho")
    faces = []
    for axis in range(3):
        q = np.moveaxis(p, axis, 0)
        v = np.empty((len(q) + 1, *q.shape[1:]))
        v[1:-1] = -np.diff(q, axis=0) / h
        # The dural face is impermeable. The other five faces have p=0
        # half a cell away, so growth can displace material out of this patch.
        v[0] = 0 if axis == 0 else -2 * q[0] / h
        v[-1] = 2 * q[-1] / h
        faces.append(np.moveaxis(v, 0, axis))
    return faces


def transport(c, faces, diffusivity, h):
    """Conservative finite-volume fluxes, minmod upwinding and Fick diffusion."""
    result = np.zeros_like(c)
    for axis, face in enumerate(faces):
        q = np.moveaxis(c, axis, 0)
        v = np.moveaxis(face, axis, 0)
        delta = np.diff(q, axis=0)
        left, right = delta[:-1], delta[1:]
        slope = np.zeros_like(q)
        slope[1:-1] = np.where(
            np.signbit(left) == np.signbit(right),
            np.copysign(np.minimum(abs(left), abs(right)), left), 0,
        )
        upwind = np.where(v[1:-1] >= 0, q[:-1] + 0.5*slope[:-1],
                          q[1:] - 0.5*slope[1:])
        flux = np.empty_like(v)
        flux[1:-1] = v[1:-1] * upwind - (diffusivity / h) * delta
        # No diffusive flux on exterior faces. No incoming tumor fraction.
        flux[0] = np.minimum(v[0], 0) * q[0]
        flux[-1] = np.maximum(v[-1], 0) * q[-1]
        result -= np.moveaxis(np.diff(flux, axis=0), 0, axis) / h
    return result


def evolve(initial, *, h=1.0, years=3, steps=12, a=0.22, b=0.25,
           diffusivity=0.35, advection=True):
    """Return annual fractions, including t=0. 'steps' is steps per year.

    With advection off retain the same material logistic growth law.
    """
    c = np.array(initial, dtype=float, copy=True)
    if c.ndim != 3 or not np.all((0 <= c) & (c <= 1)):
        raise ValueError("initial fraction must be a 3D array in [0,1]")
    if not np.isfinite([h, a, b, diffusivity]).all() or h <= 0 or min(a, b, diffusivity) < 0:
        raise ValueError("require finite, nonnegative coefficients and positive spacing")
    if steps < 1 or years < 0:
        raise ValueError("require positive steps per year and nonnegative duration")
    dt = 1 / steps

    def stage(u, t):
        growth = a * np.exp(-b*t) * u
        if advection:
            faces = velocity(growth, h)
        else:
            growth *= 1 - u
            faces = [np.zeros(np.array(u.shape) + e) for e in np.eye(3, dtype=int)]
        speed = sum(abs(v).max() for v in faces)
        if dt * (1.5*speed/h + 6*diffusivity/h**2 + a) > 1:
            raise ValueError("reduce the time step to satisfy the stability bound")
        out = u + dt * (growth + transport(u, faces, diffusivity, h))
        if not np.all((out >= -1e-12) & (out <= 1 + 1e-12)):
            raise ArithmeticError("fraction outside [0,1], refine the numerical grid")
        return out

    snapshots = [c]
    for i in range(years * steps):
        first = stage(c, i * dt)
        c = 0.5 * (c + stage(first, (i + 1) * dt))
        if (i + 1) % steps == 0:
            snapshots.append(c)
    return np.stack(snapshots)
