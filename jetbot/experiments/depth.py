"""Calibrated depth geometry and fixture hashing for target approach."""
import hashlib

import numpy as np


def connected_regions(mask, minimum=20):
    """8-connected visible depth silhouettes; no semantic or object-ID inputs.

    Joins horizontal runs instead of visiting every pixel; this runs while the
    simulator is waiting. Regions and their pixels are in raster order.
    """
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]  # exclusive, same order as starts
    rows, starts, ends = rows.tolist(), starts.tolist(), ends.tolist()
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above = 0
    for i, row in enumerate(rows):
        while above < i and (rows[above] < row-1 or (rows[above] == row-1 and ends[above] < starts[i])):
            above += 1
        j = above
        while j < i and rows[j] == row-1 and starts[j] <= ends[i]:
            a, b = root(i), root(j)
            parent[max(a, b)] = min(a, b)
            j += 1
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(root(i), []).append(i)
    regions = []
    for runs in groups.values():
        if sum(ends[i]-starts[i] for i in runs) >= minimum:
            regions.append(np.concatenate([np.column_stack((
                np.full(ends[i]-starts[i], rows[i]), np.arange(starts[i], ends[i]))) for i in runs]))
    return regions


def unproject(depth, calibration):
    depth = np.asarray(depth, dtype=np.float64)
    h, w = calibration["height"], calibration["width"]
    if depth.shape != (h, w) or calibration["depth_type"] != "distance_to_image_plane":
        raise ValueError("Depth shape/type does not match calibration")
    if calibration["units"] != "meters" or min(calibration["fx"], calibration["fy"]) <= 0:
        raise ValueError("Invalid metric pinhole calibration")
    v, u = np.indices(depth.shape, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 20)
    z = np.where(valid, depth, 0)
    # Pixel centers. USD camera right=+X, up=+Y, viewing=-Z.
    camera = np.stack(((u + .5 - calibration["cx"]) * z / calibration["fx"],
                       -(v + .5 - calibration["cy"]) * z / calibration["fy"],
                       -z, np.ones_like(z)), axis=-1)
    world = camera @ np.asarray(calibration["camera_to_world_row"])
    return world[..., :3], valid


def project(point, calibration):
    """Inverse of unproject: world point -> (u, v) pixel indices and depth; None behind the camera."""
    camera = np.append(np.asarray(point, dtype=np.float64), 1.) @ np.linalg.inv(
        np.asarray(calibration["camera_to_world_row"]))
    distance = -float(camera[2])
    if distance <= 1e-6:
        return None
    u = calibration["fx"]*camera[0]/distance+calibration["cx"]-.5
    v = -calibration["fy"]*camera[1]/distance+calibration["cy"]-.5
    return int(round(float(u))), int(round(float(v))), distance


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
