"""Bounded finger-tip and cylinder fitting in the character's rest palm."""

import numpy as np
from mathutils import Quaternion


def fit(seeds, limits, residual, iterations=22):
    """Damped least squares, with a weak preference for the starting hand shape."""
    seeds = np.asarray(seeds, dtype=float)
    bounds = np.asarray(limits, dtype=float).T
    values = np.clip(seeds, *bounds)

    def objective(sample):
        return np.r_[residual(sample), (sample - seeds) * .0008]

    for _ in range(iterations):
        error = objective(values)
        columns = []
        for index in range(len(values)):
            sample = values.copy()
            sample[index] += .3
            columns.append((objective(sample) - error) / .3)
        jacobian = np.column_stack(columns)
        system = jacobian.T @ jacobian + np.eye(len(values)) * .00004
        step = np.clip(np.linalg.solve(system, -jacobian.T @ error), -16., 16.)
        for fraction in (1., .5, .25, .125):
            candidate = np.clip(values + step * fraction, *bounds)
            if np.linalg.norm(objective(candidate)) < np.linalg.norm(error) - 1e-8:
                values = candidate
                break
        else:
            break
    return values


def sample(base, segments, rotations):
    point = base.copy()
    rotation = Quaternion()
    points = [point.copy()]
    for offset, delta in zip(segments, rotations):
        rotation = rotation @ delta
        point += rotation @ offset
        points.append(point.copy())
    return points


def fit_tips(fingers, width):
    seeds, limits, rotations, points = fingers

    def residual(values):
        thumb, index = points(rotations(values))
        return np.asarray((thumb[-1] - index[-1]) / width)

    return fit(seeds, limits, residual)


def fit_cylinder(finger, center, radius, width):
    seeds, limits, rotations, points = finger

    def radial(point):
        return np.hypot(point.y - center[0], point.z - center[1])

    def residual(values):
        _, base, middle, tip = points(rotations(values))
        segments = (base, (base + middle) * .5, middle, (middle + tip) * .5)
        return np.asarray([radial(tip) - radius, *[
            1.5 * min(0., radial(point) - radius) for point in segments
        ]]) / width

    return fit(seeds, limits, residual)
