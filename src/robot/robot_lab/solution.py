"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

Units: metres, seconds, radians. Angles counter-clockwise, ``yaw = 0`` along +x.
Grids are indexed ``occ[i, j]`` with ``i`` along x and ``j`` along y (see ``world.GridSpec``).

TODO 1  fk_2link, ik_2link                 arm kinematics (2 revolute joints)
TODO 2  inflate_grid, scan_to_grid         occupancy grid from a LiDAR scan
TODO 3  astar                              grid planner, 8-connected
TODO 4  rrt_star                           sampling planner
TODO 5  shortcut, path_curvature           smoothing and the curvature it leaves
TODO 6  pure_pursuit                       steering law for a unicycle
TODO 7  navigate                           closed loop: follow a path until goal / contact / timeout
Bonus   navigate_replan                    plan on your own LiDAR map and replan while driving
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import (DT, ROBOT_RADIUS, V_MAX, W_MAX, GridSpec, grid_segment_free, lidar_scan, resample,
                    unicycle_step, wrap)

__all__ = ["fk_2link", "ik_2link", "inflate_grid", "scan_to_grid", "astar", "rrt_star", "shortcut",
           "path_curvature", "pure_pursuit", "navigate", "navigate_replan"]


# ============================================================================ TODO 1 · arm kinematics
def fk_2link(q, l1: float = 0.4, l2: float = 0.3) -> np.ndarray:
    """Forward kinematics of a planar arm with two revolute joints, base at the origin.

    Args:
        q: Joint angles ``(q1, q2)``; ``q2`` is measured relative to link 1.
        l1, l2: Link lengths (m).

    Returns:
        End-effector position ``array([x, y])``.
    """
    # BEGIN TODO 1
    q1, q2 = q
    return np.array([l1 * math.cos(q1) + l2 * math.cos(q1 + q2),
                     l1 * math.sin(q1) + l2 * math.sin(q1 + q2)])
    # END TODO 1


def ik_2link(x: float, y: float, l1: float = 0.4, l2: float = 0.3, elbow_up: bool = True):
    """Analytic inverse kinematics of the same arm.

    Returns:
        ``array([q1, q2])`` that reaches ``(x, y)``, or ``None`` if the point is out of reach.
        ``elbow_up=True`` picks the solution with ``q2 <= 0`` (elbow above the line base -> target for a target on +x).
        Both angles wrapped to ``[-pi, pi)``.
    """
    # BEGIN TODO 1
    cos_q2 = (x*x + y*y - l1*l1 - l2*l2) / (2 * l1 * l2)
    if abs(cos_q2) > 1.0 + 1e-12:
        return None
    q2 = math.acos(float(np.clip(cos_q2, -1.0, 1.0)))
    if elbow_up:
        q2 = -q2
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return wrap(np.array([q1, q2]))
    # END TODO 1


# ============================================================================ TODO 2 · occupancy grid
def inflate_grid(occ, res: float, radius: float):
    """Grow every occupied cell by a disc of ``radius`` metres (a cell is occupied if its centre is within
    ``radius`` of an occupied cell centre). ``radius <= 0`` returns a copy."""
    # BEGIN TODO 2
    grid = np.asarray(occ, dtype=bool)
    out = grid.copy()
    if radius <= 0:
        return out
    nx, ny = grid.shape
    reach = math.floor(radius / res + 1e-12)
    for di in range(-min(reach, nx - 1), min(reach, nx - 1) + 1):
        for dj in range(-min(reach, ny - 1), min(reach, ny - 1) + 1):
            if math.hypot(di, dj) * res > radius + 1e-12:
                continue
            out[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)] |= grid[
                max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)]
    return out
    # END TODO 2


def scan_to_grid(ranges, angles, pose, spec: GridSpec, max_range: float = 6.0, inflate: float = 0.0, occ=None):
    """Mark the end point of every beam that hit something (``range < max_range``) as occupied, then inflate.

    Args:
        ranges, angles: From ``world.lidar_scan`` (angles relative to the robot heading).
        pose: Robot pose ``(x, y, yaw)`` at the time of the scan.
        spec: Grid geometry; end points outside the grid are ignored.
        inflate: Inflation radius (m) applied with ``inflate_grid``.
        occ: Optional existing grid (hits before inflation) to add to; it is not modified.

    Returns:
        ``(hits, occ_inflated)``: the raw hit grid (use it as ``occ`` for the next scan) and the inflated grid.
    """
    # BEGIN TODO 2
    hits = np.zeros(spec.shape, dtype=bool) if occ is None else np.array(occ, dtype=bool, copy=True)
    x, y, yaw = pose
    for distance, angle in zip(ranges, angles):
        if 0 <= distance < max_range:
            bearing = yaw + angle
            end_x = x + distance * math.cos(bearing)
            end_y = y + distance * math.sin(bearing)
            # Stabilize endpoints that fall exactly on a cell boundary.
            cell = (math.floor((end_x - spec.x0) / spec.res + 1e-12),
                    math.floor((end_y - spec.y0) / spec.res + 1e-12))
            if spec.inside(cell):
                hits[cell] = True
    return hits, inflate_grid(hits, spec.res, inflate)
    # END TODO 2


# ============================================================================ TODO 3 · A*
def astar(occ, start, goal):
    """A* on an 8-connected grid.

    Moves cost 1 (straight) or sqrt(2) (diagonal); a diagonal move is allowed only if both side cells are free
    (no corner cutting). Use an admissible heuristic (octile or Euclidean distance).

    Args:
        occ: Bool grid, ``True`` = blocked.
        start, goal: Cells ``(i, j)``.

    Returns:
        ``(path, n_expanded)``: list of cells from start to goal inclusive (``None`` if no path or if start/goal
        is blocked or outside the grid) and the number of cells popped from the open list.
    """
    # BEGIN TODO 3
    nx, ny = occ.shape
    for i, j in (start, goal):
        if not (0 <= i < nx and 0 <= j < ny) or occ[i, j]:
            return None, 0
    gi, gj = goal
    frontier = [(math.hypot(gi - start[0], gj - start[1]), 0.0, start)]
    costs = {start: 0.0}
    parents = {}
    expanded = 0
    moves = [(di, dj, math.hypot(di, dj)) for di in (-1, 0, 1)
             for dj in (-1, 0, 1) if di or dj]
    while frontier:
        _, cost, cell = heapq.heappop(frontier)
        if cost > costs[cell]:
            continue
        expanded += 1
        if cell == goal:
            path = [cell]
            while cell != start:
                cell = parents[cell]
                path.append(cell)
            return path[::-1], expanded
        i, j = cell
        for di, dj, distance in moves:
            a, b = i + di, j + dj
            if not (0 <= a < nx and 0 <= b < ny) or occ[a, b]:
                continue
            if di and dj and (occ[i, b] or occ[a, j]):
                continue
            neighbor = (a, b)
            new_cost = cost + distance
            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                parents[neighbor] = cell
                priority = new_cost + math.hypot(gi - a, gj - b)
                heapq.heappush(frontier, (priority, new_cost, neighbor))
    return None, expanded
    # END TODO 3


# ============================================================================ TODO 4 · RRT*
def rrt_star(is_free, start, goal, bounds, rng, n_iter: int = 1500, step: float = 0.5, radius: float = 1.0,
             goal_bias: float = 0.1, goal_tol: float = 0.3):
    """RRT* in the plane.

    Each iteration: sample a point (the goal with probability ``goal_bias``, else uniform in ``bounds``), steer
    from the nearest node at most ``step`` m towards it, and if ``is_free(nearest, new)``:
    choose the parent among the nodes within ``radius`` that gives the lowest cost-to-come through a free segment,
    then rewire those neighbours through the new node when that lowers their cost.
    Keep iterating after the goal is first reached (that is what makes it RRT*, not RRT).

    Args:
        is_free: ``is_free(a, b) -> bool`` for the straight segment ``a -> b``.
        start, goal: ``(x, y)``.
        bounds: ``(xmin, ymin, xmax, ymax)``.
        rng: ``np.random.Generator`` (use only this for randomness).
        goal_tol: A node within this distance of the goal with a free segment to it can finish the path.

    Returns:
        ``(path, info)``: ``path`` is an ``(N, 2)`` array from start to exactly ``goal`` (``None`` if not found);
        ``info = {"n_nodes": int, "cost": float (path length, inf if none), "first_iter": int or None}``
        where ``first_iter`` is the iteration at which the goal was first reached.
    """
    # BEGIN TODO 4
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    low, high = np.asarray(bounds[:2]), np.asarray(bounds[2:])
    nodes = np.empty((n_iter + 1, 2))
    nodes[0] = start
    costs = np.zeros(n_iter + 1)
    parents = [-1]
    children = [set()]
    goal_nodes = []
    first_iter = None
    if np.linalg.norm(goal - start) <= goal_tol and is_free(start, goal):
        goal_nodes.append(0)
        first_iter = 0

    for iteration in range(1, n_iter + 1):
        sample = goal if rng.random() < goal_bias else rng.uniform(low, high)
        count = len(parents)
        squared = np.sum((nodes[:count] - sample)**2, axis=1)
        nearest = int(np.argmin(squared))
        distance = math.sqrt(squared[nearest])
        if distance < 1e-12:
            continue
        new = nodes[nearest] + (sample - nodes[nearest]) * min(1.0, step / distance)
        if not is_free(nodes[nearest], new):
            continue

        distances = np.linalg.norm(nodes[:count] - new, axis=1)
        neighbors = np.flatnonzero(distances <= radius)
        parent = nearest
        best = costs[nearest] + distances[nearest]
        for candidate in neighbors:
            through = costs[candidate] + distances[candidate]
            if through < best and is_free(nodes[candidate], new):
                parent, best = int(candidate), through

        nodes[count], costs[count] = new, best
        parents.append(parent)
        children.append(set())
        children[parent].add(count)
        for neighbor in neighbors:
            through = best + distances[neighbor]
            if through + 1e-12 >= costs[neighbor] or not is_free(new, nodes[neighbor]):
                continue
            children[parents[neighbor]].remove(neighbor)
            parents[neighbor] = count
            children[count].add(neighbor)
            reduction = costs[neighbor] - through
            descendants = [neighbor]
            while descendants:
                node = descendants.pop()
                costs[node] -= reduction
                descendants.extend(children[node])
        if np.linalg.norm(goal - new) <= goal_tol and is_free(new, goal):
            goal_nodes.append(count)
            if first_iter is None:
                first_iter = iteration

    info = {"n_nodes": len(parents), "cost": math.inf, "first_iter": first_iter}
    if not goal_nodes:
        return None, info
    last = min(goal_nodes, key=lambda node: costs[node] + np.linalg.norm(goal - nodes[node]))
    info["cost"] = float(costs[last] + np.linalg.norm(goal - nodes[last]))
    path = [goal] if np.any(nodes[last] != goal) else []
    while last >= 0:
        path.append(nodes[last])
        last = parents[last]
    return np.array(path[::-1]), info
    # END TODO 4


# ============================================================================ TODO 5 · smoothing
def shortcut(path, is_free, rng, n_iter: int = 200):
    """Random shortcutting: pick two points on the path, and if the straight segment between them is free,
    replace everything in between by that segment. The first and last points never move.

    Returns:
        ``(N, 2)`` array, never longer than the input path.
    """
    # BEGIN TODO 5
    points = np.asarray(path, float)
    for _ in range(n_iter):
        if len(points) < 3:
            break
        i, j = sorted(rng.choice(len(points), size=2, replace=False))
        if j > i + 1 and is_free(points[i], points[j]):
            points = np.concatenate((points[:i + 1], points[j:]))
    return points
    # END TODO 5


def path_curvature(path, spacing: float = 0.05) -> np.ndarray:
    """Curvature (1/m) along the path after ``world.resample(path, spacing)``.

    For three consecutive points ``a, b, c`` use the Menger curvature ``4 * area(a, b, c) / (|ab| |bc| |ca|)``
    with a sign: positive for a left turn. Returns an array with one value per interior point
    (empty if fewer than 3 points).
    """
    # BEGIN TODO 5
    points = resample(path, spacing)
    segments = np.diff(points, axis=0)
    a, b = segments[:-1], segments[1:]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1)
    return np.divide(2 * cross, denominator, out=np.zeros_like(cross), where=denominator > 0)
    # END TODO 5


# ============================================================================ TODO 6 · pure pursuit
def pure_pursuit(pose, path, idx: int, lookahead: float, v_ref: float = 0.6, w_max: float = W_MAX):
    """Pure pursuit for a unicycle.

    1. Move ``idx`` forward (never backward) to the path point closest to the robot, searching only a short
       window ahead (at most ``2 * lookahead`` m of path) so a path that comes back near itself is not skipped.
    2. Target = first path point at least ``lookahead`` m from the robot, searching forward from ``idx``;
       if none is that far, the last point.
    3. ``alpha`` = bearing of the target in the robot frame. If ``|alpha| > pi/2`` turn in place:
       ``v = 0, w = w_max * sign(alpha)``. Otherwise ``w = 2 v_ref sin(alpha) / L`` with ``L`` the distance to the
       target; if ``|w| > w_max`` clip it and lower ``v`` so the turning radius stays the same.

    Args:
        pose: ``(x, y, yaw)``.
        path: ``(N, 2)`` points, densely spaced (use ``world.resample``).

    Returns:
        ``(v, w, idx, target)``.
    """
    # BEGIN TODO 6
    points = np.asarray(path, float)
    ahead = points[idx:]
    arc_lengths = np.cumsum(np.linalg.norm(np.diff(ahead, axis=0), axis=1))
    window = 1 + np.searchsorted(arc_lengths, 2 * lookahead, side="right")
    offset = ahead - np.asarray(pose[:2])
    distances = np.linalg.norm(offset, axis=1)
    advance = int(np.argmin(distances[:window]))
    idx += advance
    candidates = np.flatnonzero(distances[advance:] >= lookahead)
    target_idx = advance + int(candidates[0]) if len(candidates) else len(ahead) - 1
    dx, dy = offset[target_idx]
    length = distances[target_idx]
    target = ahead[target_idx]
    if length < 1e-12:
        return 0.0, 0.0, idx, target
    alpha = float(wrap(math.atan2(dy, dx) - pose[2]))
    if abs(alpha) > math.pi / 2:
        return 0.0, math.copysign(w_max, alpha), idx, target
    w = 2 * v_ref * math.sin(alpha) / length
    if abs(w) > w_max:
        return v_ref * w_max / abs(w), math.copysign(w_max, w), idx, target
    return v_ref, w, idx, target
    # END TODO 6


# ============================================================================ TODO 7 · closed loop
def navigate(world, path, lookahead: float = 0.6, v_ref: float = 0.6, max_time: float = 60.0, goal_tol: float = 0.15,
             start_pose=None):
    """Follow ``path`` with ``pure_pursuit`` on the simulated robot until one of:

    * ``"goal"``: the robot centre is within ``goal_tol`` of the last path point,
    * ``"collision"``: ``world.collides(xy)`` after a step (stop there),
    * ``"timeout"``: ``max_time`` seconds elapsed.

    Steps: resample the path every 0.05 m; state ``[x, y, yaw, v, w]`` starts at ``start_pose`` (default
    ``world.start``) at rest; each step call ``pure_pursuit`` then ``unicycle_step`` from ``world.py`` (time step ``DT``).
    Within ``lookahead`` of the goal, scale ``v_ref`` by ``distance / lookahead`` (but at least 0.1 m/s) so the
    robot does not overshoot.

    Returns:
        ``{"status": str, "time": float, "traj": (T+1, 5) array of states including the start}``.
    """
    # BEGIN TODO 7
    points = resample(path, 0.05)
    start = world.start if start_pose is None else start_pose
    state = np.array([*start[:3], 0.0, 0.0], dtype=float)
    trajectory = [state]
    idx = 0
    status = "timeout"
    steps = int(math.floor(max_time / DT + 1e-9))
    for tick in range(steps + 1):
        distance = float(np.linalg.norm(points[-1] - state[:2]))
        if distance <= goal_tol:
            status = "goal"
            break
        if tick == steps:
            break
        speed = max(0.1, v_ref * distance / lookahead) if distance < lookahead else v_ref
        v, w, idx, _ = pure_pursuit(state[:3], points, idx, lookahead, speed)
        state = unicycle_step(state, v, w)
        trajectory.append(state)
        if world.collides(state[:2]):
            status = "collision"
            break
    return {"status": status, "time": (len(trajectory) - 1) * DT, "traj": np.array(trajectory)}
    # END TODO 7


# ============================================================================ Bonus · plan on your own map
def navigate_replan(world, lookahead: float = 0.6, v_ref: float = 0.6, res: float = 0.05,
                    inflate: float = ROBOT_RADIUS + 0.05, noise_std: float = 0.0, replan_every: float = 1.0,
                    max_time: float = 90.0, goal_tol: float = 0.15, seed: int = 0, n_beams: int = 180):
    """Drive from ``world.start`` to ``world.goal`` WITHOUT the prior map: the robot starts with an empty grid
    (unknown = free), scans with ``lidar_scan(world, pose, n_beams, noise_std=noise_std, rng=...)``, adds the hits
    with your ``scan_to_grid``, plans with your ``astar`` on the inflated grid and follows with ``pure_pursuit``.
    Every ``replan_every`` seconds it scans again and replans from where it is. If the robot's own cell or the goal
    cell becomes blocked in the inflated grid, clear a disc of ``inflate`` around it before planning.

    Returns:
        ``{"status": "goal"|"collision"|"timeout"|"no_path", "time", "traj", "n_replans", "map_hits": int}``.
    """
    # BEGIN BONUS
    raise NotImplementedError("bonus chưa làm")
    # END BONUS
