#!/usr/bin/env python3
"""
Segment walls from a point cloud that is already:
    - pre-filtered (voxel + SOR),
    - floor/ceiling removed,
    - vertical-only (by normals).

This script runs ONLY:
4) Iterative plane RANSAC (for vertical walls)
5) DBSCAN per plane + merging nearby clusters
6) FINAL: aggressive merge of overlapping/duplicate wall labels

Usage (from ~/ptv3/sonata_pipeline):

  conda activate ptv3
  python3 result1_real/segment_walls_from_vertical_batch_t2.py \
      ../outputs/batch1_verticals_strict.ply \
      ../outputs/walls_batch1_to_1

"""

import argparse
import os
from pathlib import Path
import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from itertools import combinations

# ------------------ PARAMETERS (same as original t2) ------------------ #
VOXEL_SIZE = 0.03          # kept for consistency (not used here)
SOR_NB_NEIGHBORS = 30      # "
SOR_STD_RATIO = 1.5        # "

VERTICAL_AXIS = np.array([0.0, 0.0, 1.0])  # z-up
MAX_FLOOR_TILT_DEG = 10.0   # not used (floor already removed)
MAX_WALL_TILT_DEG = 10.0    # how much a wall can tilt from vertical

RANSAC_DIST_THRESH = 0.03   # m; depends on point spacing
RANSAC_N = 3
RANSAC_NUM_ITERS = 1200

MIN_PLANE_INLIERS = 1200    # min points for accepting a plane (was 2000)
MAX_PLANES = 80             # allow more planes in long corridor (was 50)

DBSCAN_EPS = 0.20           # m radius in plane coordinates
DBSCAN_MIN_SAMPLES = 15
MIN_CLUSTER_POINTS = 200     # keep small walls too

MERGE_GAP_UV = 0.30          # m; max distance between clusters' 2D bboxes

# FINAL merge across walls
ANGLE_MERGE_MAX_DEG = 60.0   # normals closer than this considered "similar"
MERGE_PARALLEL_DIST = 0.40   # m; parallel planes closer than this merged
MERGE_OVERLAP_UV = 0.40      # m; overlap in the wall's local u-v

# --------------------------------------------------------------------- #


def angle_with_axis(normal: np.ndarray, axis: np.ndarray) -> float:
    """Return angle in degrees between plane normal and a reference axis."""
    normal = normal / np.linalg.norm(normal)
    axis = axis / np.linalg.norm(axis)
    cosang = np.clip(np.dot(normal, axis), -1.0, 1.0)
    return np.degrees(np.arccos(cosang))


def iterative_ransac_vertical_planes(pcd: o3d.geometry.PointCloud):
    """
    4) Iterative RANSAC on (already-vertical) cloud to extract wall planes.

    IMPORTANT CHANGE:
    - Don't stop after the first bad plane.
    - Keep trying until we either run out of points, reach MAX_PLANES,
      or hit too many failed candidates in a row.
    """
    print("[INFO] Starting iterative RANSAC for vertical planes...")
    planes = []
    remaining = pcd

    MAX_FAILED_IN_ROW = 10
    failed_in_row = 0
    plane_idx = 0

    while (
        len(remaining.points) >= MIN_PLANE_INLIERS
        and len(planes) < MAX_PLANES
        and failed_in_row < MAX_FAILED_IN_ROW
    ):
        plane_idx += 1
        plane_model, inliers = remaining.segment_plane(
            distance_threshold=RANSAC_DIST_THRESH,
            ransac_n=RANSAC_N,
            num_iterations=RANSAC_NUM_ITERS
        )
        a, b, c, d = plane_model
        normal = np.array([a, b, c], dtype=float)
        angle_deg = angle_with_axis(normal, VERTICAL_AXIS)

        if angle_deg >= (90 - MAX_WALL_TILT_DEG) and len(inliers) >= MIN_PLANE_INLIERS:
            # Accept as wall
            plane_pcd = remaining.select_by_index(inliers)
            planes.append((plane_model, plane_pcd))
            remaining = remaining.select_by_index(inliers, invert=True)
            failed_in_row = 0  # reset failures

            print(
                f"  Plane {plane_idx}: ACCEPTED as wall with "
                f"{len(plane_pcd.points)} pts "
                f"(angle to vertical axis ≈ {angle_deg:.2f} deg). "
                f"Remaining: {len(remaining.points)}"
            )
        else:
            # Reject candidate but KEEP SEARCHING (no break!)
            remaining = remaining.select_by_index(inliers, invert=True)
            failed_in_row += 1
            print(
                f"  Plane {plane_idx}: rejected as wall "
                f"(angle ≈ {angle_deg:.2f} deg, inliers={len(inliers)}). "
                f"Consecutive failed planes: {failed_in_row}"
            )

    print(f"[INFO] Found {len(planes)} vertical planes before DBSCAN splitting.")
    return planes


def orthonormal_basis_from_normal(n: np.ndarray):
    """Given a normal n, return two orthonormal vectors u,v on the plane."""
    n = n / np.linalg.norm(n)
    if abs(n[0]) < 0.9:
        a = np.array([1.0, 0.0, 0.0])
    else:
        a = np.array([0.0, 1.0, 0.0])
    u = a - np.dot(a, n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def project_points_to_plane_uv(points: np.ndarray, origin: np.ndarray, normal: np.ndarray):
    """
    Project 3D points (N,3) to 2D (N,2) in the plane's local coordinates.
    normal defines the plane, origin is any point on the plane.
    """
    u, v = orthonormal_basis_from_normal(normal)
    rel = points - origin
    u_coords = rel @ u
    v_coords = rel @ v
    return np.vstack([u_coords, v_coords]).T


def dbscan_clusters_in_plane(plane_pcd: o3d.geometry.PointCloud,
                             plane_model: np.ndarray,
                             plane_index: int):
    """
    For a single plane: cluster points in its local 2D coordinates (u,v).
    Returns list of plane_pcds for each cluster (wall segment).
    """
    pts = np.asarray(plane_pcd.points)
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=float)
    normal = normal / np.linalg.norm(normal)

    # pick a point on the plane: e.g. the centroid
    centroid = pts.mean(axis=0)
    # project to (u,v)
    uv = project_points_to_plane_uv(pts, centroid, normal)

    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    labels = db.fit_predict(uv)

    clusters = []
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"[INFO] Plane #{plane_index}: DBSCAN found {n_clusters} clusters (incl. noise).")

    for lbl in set(labels):
        if lbl == -1:
            continue
        mask = (labels == lbl)
        cluster_pts = pts[mask]
        if len(cluster_pts) < MIN_CLUSTER_POINTS:
            continue
        cluster_pcd = o3d.geometry.PointCloud()
        cluster_pcd.points = o3d.utility.Vector3dVector(cluster_pts)
        clusters.append(cluster_pcd)

    print(f"[INFO] Plane #{plane_index}: kept {len(clusters)} clusters after size filter.")
    return clusters


def bounding_box_uv(points: np.ndarray, plane_model: np.ndarray):
    """
    Compute min/max in local (u,v) coordinates for a set of points.
    Returns (u_min, u_max, v_min, v_max)
    """
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=float)
    normal = normal / np.linalg.norm(normal)
    centroid = points.mean(axis=0)
    uv = project_points_to_plane_uv(points, centroid, normal)

    u_min, v_min = uv.min(axis=0)
    u_max, v_max = uv.max(axis=0)
    return u_min, u_max, v_min, v_max


def clusters_are_mergeable_2d(pts_a: np.ndarray,
                              pts_b: np.ndarray,
                              plane_model: np.ndarray,
                              gap_uv: float) -> bool:
    """
    Check if 2 clusters A,B in the same plane are close enough in 2D (u,v)
    to be merged along the wall direction.
    """
    umin_a, umax_a, vmin_a, vmax_a = bounding_box_uv(pts_a, plane_model)
    umin_b, umax_b, vmin_b, vmax_b = bounding_box_uv(pts_b, plane_model)

    # Overlap in v?
    overlap_v = not (vmax_a < vmin_b or vmax_b < vmin_a)
    if not overlap_v:
        return False

    # gap in u dimension
    gap_u1 = max(0.0, umin_b - umax_a)
    gap_u2 = max(0.0, umin_a - umax_b)
    gap_u = min(gap_u1, gap_u2)
    return gap_u <= gap_uv


def merge_clusters_in_plane(clusters, plane_model: np.ndarray):
    """
    Merge clusters in the same plane that are close along the wall direction.
    """
    merged = list(clusters)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = set()

        for i, j in combinations(range(len(merged)), 2):
            if i in used or j in used:
                continue

            pts_i = np.asarray(merged[i].points)
            pts_j = np.asarray(merged[j].points)
            if clusters_are_mergeable_2d(pts_i, pts_j, plane_model, MERGE_GAP_UV):
                comb = o3d.geometry.PointCloud()
                comb.points = o3d.utility.Vector3dVector(
                    np.vstack([pts_i, pts_j])
                )
                used.add(i)
                used.add(j)
                new_merged.append(comb)
                changed = True

        # add leftover clusters
        for idx, c in enumerate(merged):
            if idx not in used:
                new_merged.append(c)

        merged = new_merged

    print(f"[INFO] After in-plane merging, we have {len(merged)} segments.")
    return merged


def plane_normal_and_offset(plane_model):
    a, b, c, d = plane_model
    n = np.array([a, b, c], dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0:
        norm = 1.0
    n /= norm
    d /= norm
    return n, d


def planes_are_mergeable_global(pm_a, pm_b, seg_a_pts, seg_b_pts):
    """
    Decide if two wall segments (with plane models pm_a, pm_b) can be merged
    in the final global merging step (e.g. long corridor walls, similar normals).
    """
    n_a, d_a = plane_normal_and_offset(pm_a)
    n_b, d_b = plane_normal_and_offset(pm_b)

    # angle between normals
    angle = angle_with_axis(n_a, n_b)  # reuse helper
    if angle > ANGLE_MERGE_MAX_DEG:
        return False

    # parallel distance
    dist_planes = abs(d_a - d_b)
    if dist_planes > MERGE_PARALLEL_DIST:
        return False

    # overlap in local uv on plane A
    umin_a, umax_a, vmin_a, vmax_a = bounding_box_uv(seg_a_pts, pm_a)
    umin_b, umax_b, vmin_b, vmax_b = bounding_box_uv(seg_b_pts, pm_a)

    # relative overlap in v
    overlap_v = not (vmax_a < vmin_b or vmax_b < vmin_a)
    if not overlap_v:
        return False

    # check gap/overlap in u
    gap_u1 = max(0.0, umin_b - umax_a)
    gap_u2 = max(0.0, umin_a - umax_b)
    gap_u = min(gap_u1, gap_u2)
    if gap_u > MERGE_OVERLAP_UV:
        return False

    return True


def final_merge_across_planes(segments, segment_plane_models):
    """
    segments: list of o3d point clouds (each is a wall segment)
    segment_plane_models: list of plane models for each segment

    We'll repeatedly merge segments that are judged mergeable.
    """
    print("[INFO] Starting FINAL global merging of wall segments...")
    merged_segments = list(segments)
    merged_plane_models = list(segment_plane_models)

    changed = True
    while changed:
        changed = False
        new_segments = []
        new_plane_models = []
        used = set()

        for i, j in combinations(range(len(merged_segments)), 2):
            if i in used or j in used:
                continue

            seg_a = merged_segments[i]
            seg_b = merged_segments[j]
            pm_a = merged_plane_models[i]
            pm_b = merged_plane_models[j]

            pts_a = np.asarray(seg_a.points)
            pts_b = np.asarray(seg_b.points)

            if planes_are_mergeable_global(pm_a, pm_b, pts_a, pts_b):
                comb = o3d.geometry.PointCloud()
                comb.points = o3d.utility.Vector3dVector(
                    np.vstack([pts_a, pts_b])
                )
                # keep plane model of first
                used.add(i)
                used.add(j)
                new_segments.append(comb)
                new_plane_models.append(pm_a)
                changed = True

        for idx, (seg, pm) in enumerate(zip(merged_segments, merged_plane_models)):
            if idx not in used:
                new_segments.append(seg)
                new_plane_models.append(pm)

        merged_segments = new_segments
        merged_plane_models = new_plane_models

    print(f"[INFO] After FINAL global merging, we have {len(merged_segments)} walls.")
    return merged_segments, merged_plane_models


def colorize_segments_random(segments):
    """
    Assign a random color to each segment. Return new colored clouds.
    """
    colored = []
    for seg in segments:
        color = np.random.rand(3)
        pts = np.asarray(seg.points)
        c = np.tile(color, (pts.shape[0], 1))
        seg_c = o3d.geometry.PointCloud()
        seg_c.points = o3d.utility.Vector3dVector(pts)
        seg_c.colors = o3d.utility.Vector3dVector(c)
        colored.append(seg_c)
    return colored


def save_segments_to_dir(segments, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pts = []
    all_cols = []

    for idx, seg in enumerate(segments, start=1):
        pts = np.asarray(seg.points)
        if seg.has_colors():
            cols = np.asarray(seg.colors)
        else:
            cols = np.ones_like(pts) * np.random.rand(3)

        seg_pcd = o3d.geometry.PointCloud()
        seg_pcd.points = o3d.utility.Vector3dVector(pts)
        seg_pcd.colors = o3d.utility.Vector3dVector(cols)

        fname = out_dir / f"wall_{idx:03d}.ply"
        o3d.io.write_point_cloud(str(fname), seg_pcd, write_ascii=False)
        print(f"[INFO] Saved segment {idx} -> {fname}")

        all_pts.append(pts)
        all_cols.append(cols)

    if all_pts:
        pts_all = np.vstack(all_pts)
        cols_all = np.vstack(all_cols)
        all_pcd = o3d.geometry.PointCloud()
        all_pcd.points = o3d.utility.Vector3dVector(pts_all)
        all_pcd.colors = o3d.utility.Vector3dVector(cols_all)
        all_fname = out_dir / "walls_all_colored.ply"
        o3d.io.write_point_cloud(str(all_fname), all_pcd, write_ascii=False)
        print(f"[INFO] Saved all walls combined -> {all_fname}")
    else:
        print("[WARN] No segments to save (all_pts empty).")


def main():
    parser = argparse.ArgumentParser(
        description="Segment vertical walls from preprocessed vertical-only cloud."
    )
    parser.add_argument("input_ply", type=str,
                        help="Input PLY (vertical-only cloud).")
    parser.add_argument("out_dir", type=str,
                        help="Output directory for wall segments.")
    args = parser.parse_args()

    input_ply = Path(args.input_ply)
    out_dir = Path(args.out_dir)

    if not input_ply.is_file():
        raise FileNotFoundError(f"Input PLY not found: {input_ply}")

    print(f"[INFO] Loading input point cloud: {input_ply}")
    pcd = o3d.io.read_point_cloud(str(input_ply))
    print(pcd)

    # 4) Iterative RANSAC to find vertical planes
    planes = iterative_ransac_vertical_planes(pcd)

    # 5) DBSCAN per plane + merging clusters in the same plane
    all_segments = []
    all_plane_models = []

    for i, (plane_model, plane_pcd) in enumerate(planes, start=1):
        clusters = dbscan_clusters_in_plane(plane_pcd, plane_model, i)
        merged_clusters = merge_clusters_in_plane(clusters, plane_model)
        all_segments.extend(merged_clusters)
        all_plane_models.extend([plane_model] * len(merged_clusters))

    print(f"[INFO] Total segments from all planes (before FINAL merge): {len(all_segments)}")

    # 6) FINAL global merging across planes
    final_segments, final_plane_models = final_merge_across_planes(
        all_segments, all_plane_models
    )

    # color and save
    colored_segments = colorize_segments_random(final_segments)
    save_segments_to_dir(colored_segments, out_dir)


if __name__ == "__main__":
    main()