"""잎 스캔: 줄기를 따라 잎(소엽)을 분지(같은 잎자루 끝 묶음, 겹잎)로 묶는다 — 뿌리 → 줄기 → 잎자루 → 잎.

콩처럼 잎자루 하나에 잎 3장이 달리는 식물에서 분지 수를 세고, 잎 번호를 뿌리에서 가까운 분지부터 매기려고 쓴다.
  1. 기점: 뿌리(갈색 덩어리)와 맞닿은 줄기 끝. 뿌리가 없으면(떼어 놓은 겹잎·가지) 덩어리마다 가장 굵은 곳.
  2. 기점에서 식물(줄기·잎) 위로 최단 경로 나무를 만든다 (반 크기 그림, 한 걸음 비용: 줄기 1, 잎 몸통 위 STEP_LEAF,
     끊긴 틈 STEP_GAP — 가는 잎자루가 바닥색에 묻혀 끊겨도 GAP_CM까지는 건너감). 줄기 = 식물 중 잎 몸통(가는 부분을
     깎아 낸 것)이 아닌 곳. 서로 다른 소엽 사이는 곧장 못 건너감 (겹쳐 놓인 이웃 잎으로 새지 않게).
  3. 소엽마다 경로가 처음 닿은 잎 안쪽 점(잎자루가 붙은 곳)을 찾고, 경로가 가장 늦게 갈라지는 짝과 묶는다
     (같은 겹잎 소엽은 잎자루 끝에서, 다른 겹잎과는 그보다 뿌리 쪽 마디에서 갈라짐). 짝까지 거리가 PAIR_CM을 넘으면
     혼자 둔다. 가까운 짝부터 묶되 한 묶음은 MAX_LEAFLETS장까지.
     덩어리에 소엽이 MAX_LEAFLETS장 이하면(떼어 놓은 겹잎) 그래프 없이 덩어리째 한 겹잎.
  4. 다른 소엽의 경로가 지나가는 작은 덩어리(< NODE_CM2)는 줄기 마디·잎자루 토막 → 잎이 아님.
  5. 뿌리가 있는 사진에서 묶음 전체가 APEX_CM2보다 작으면 생장점·어린 잎 (겹잎 수에 안 셈), 뿌리와 안 이어졌으면 부스러기.
     뿌리에서 줄기를 따라 가장 먼 혼자 달린 덩어리가 APEX_TIP_CM2보다 작으면 원줄기 끝 생장점 (말린 어린 잎 덩어리).
  6. 분지 번호(1, 2, …): 뿌리에서 갈라지는 점까지 줄기를 따라 잰 거리 순 (뿌리가 없으면 leafscan이 읽는 순서로).
"""
import heapq

import cv2
import numpy as np

SCALE = 0.5               # 경로 나무를 만들 그림 배율 (작업 크기의 절반이면 잎자루도 이어짐)
STEP_LEAF = 4.0           # 잎 위를 지나는 한 걸음 비용 (줄기 = 1). 잎이 줄기를 덮으면 잎 위로 돌아감
STEP_GAP = 10.0           # 끊긴 틈(식물 아님)을 건너는 한 걸음 비용
GAP_CM = 0.3              # 이만큼 떨어진 틈까지 건너감
PAIR_CM = 6.0             # 소엽과 가장 늦게 갈라지는 짝까지 거리가 둘 다 이 안이면 같은 겹잎 (콩 끝 작은잎자루 ≈ 1–3 cm, 경로가 굽어 더 길게 잼)
SAME_CM = 0.3             # 두 경로가 이만큼 안에 나란히 가면 같은 길 (잎자루 폭)
TIE_CM = 0.5              # 갈라지는 점이 이만큼 안에서 같으면 같은 점 (세 소엽이 한 점에서 갈라짐)
MAX_LEAFLETS = 3          # 한 겹잎의 최대 소엽 수
NODE_CM2 = 4.0            # 다른 잎으로 가는 길목에 있는 이보다 작은 덩어리 = 줄기 마디·잎자루 토막
APEX_CM2 = 3.0            # 묶음 전체가 이보다 작으면 생장점·어린 잎 (펴지기 전 잎)
APEX_TIP_CM2 = 10.0       # 뿌리에서 줄기를 따라 가장 먼 혼자 달린 덩어리가 이보다 작으면 원줄기 끝 생장점 (말린 어린 잎 포함)
ROOT_HUE = (40.0, 95.0)   # 뿌리 색상각 (갈색·황갈색). 잎(97° 이상)과 안 겹침
ROOT_CHROMA = 12.0
ROOT_MIN_CM2 = 5.0       # 마른 꽃·턱잎 조각(≈ 3 cm²)은 뿌리가 아님
_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def find_root(lab, fg, region, objects, ppc):
    """뿌리 덩어리 bool (없으면 None): 판(region) 위, 바닥색이 아닌(objects) 갈색 픽셀 덩어리 중 식물과 GAP_CM 안에
    닿는 가장 큰 것 (ROOT_MIN_CM2 이상)."""
    C = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    brown = region & objects & ~fg & (C >= ROOT_CHROMA) & (h >= ROOT_HUE[0]) & (h < ROOT_HUE[1])
    brown = cv2.morphologyEx(brown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(brown, connectivity=8)
    near = cv2.dilate(fg.astype(np.uint8), _disk(max(1, int(GAP_CM * ppc)))) > 0
    best, area = None, ROOT_MIN_CM2 * ppc ** 2
    for v in range(1, n):
        if st[v, cv2.CC_STAT_AREA] >= area and (near & (cc == v)).any():
            best, area = v, st[v, cv2.CC_STAT_AREA]
    return None if best is None else cc == best


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _shrink(m, s):
    h, w = m.shape
    return cv2.resize(m.astype(np.uint8), (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_NEAREST)


def _dijkstra(cost, sources, D, G, pred, labels=None):
    """평평하게 편 비용 지도(0 = 못 감) 위 다중 기점 최단 경로. D(비용)·G(길이 px)·pred(앞 칸)를 채운다.
    labels를 주면 서로 다른 소엽 사이를 곧장 건너가지 못한다 (겹쳐 놓인 이웃 잎으로 새지 않고 줄기·잎자루를 거침)."""
    H, W = cost.shape
    cf = cost.ravel()
    lf = labels.ravel() if labels is not None else np.zeros(H * W, np.int32)
    pq = []
    for s in sources:
        D[s], G[s], pred[s] = 0.0, 0.0, -1
        pq.append((0.0, s))
    heapq.heapify(pq)
    steps = [(dy * W + dx, dy, dx, 1.4142135 if dy and dx else 1.0) for dy, dx in _N8]
    while pq:
        d, i = heapq.heappop(pq)
        if d > D[i]:
            continue
        y, x = divmod(i, W)
        for off, dy, dx, ln in steps:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W:
                j = i + off
                c = cf[j]
                if c > 0 and not (lf[i] and lf[j] and lf[i] != lf[j]):
                    nd = d + c * ln
                    if nd < D[j]:
                        D[j], G[j], pred[j] = nd, G[i] + ln, i
                        heapq.heappush(pq, (nd, j))


def group(labels, fg, core, ppc, root=None, areas_cm2=None):
    """labels: 소엽 후보 라벨 (작업 크기, 0 = 없음). fg: 줄기까지 포함한 식물 bool. core: 잎 몸통 bool (줄기를 떼려고
    가는 부분을 깎아 낸 것 — fg 중 몸통이 아닌 곳이 줄기·잎자루). ppc: 작업 크기 px/cm. root: 뿌리 bool 또는 None.
    areas_cm2: {라벨: 면적}.
    → dict(compound={라벨: 겹잎 순번 1..}, node=set(줄기 마디 라벨), apex=set(생장점 라벨), loose=set(식물과 떨어진 부스러기),
           base_cm={라벨: 기점에서 잎이 붙은 곳까지 줄기 길이}, has_root)."""
    s = SCALE
    ppc_s = ppc * s
    lab_s = cv2.resize(labels.astype(np.float32), (max(1, round(labels.shape[1] * s)), max(1, round(labels.shape[0] * s))),
                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
    fg_s = _shrink(fg | (labels > 0), s) > 0
    core = (_shrink(core, s) > 0) & (lab_s > 0)
    dom = cv2.dilate(fg_s.astype(np.uint8), _disk(max(1, int(round(GAP_CM * ppc_s))))) > 0
    cost = np.where(fg_s, 1.0, STEP_GAP)
    cost[core] = STEP_LEAF
    cost[~dom] = 0.0
    H, W = cost.shape
    N = H * W
    D = np.full(N, np.inf)
    G = np.zeros(N)
    pred = np.full(N, -1, np.int64)
    src_of = np.full(N, -1, np.int64)                  # 각 칸이 어느 기점에서 왔나 (덩어리 구분)
    flat = lab_s.ravel()
    area = areas_cm2 or {}

    pieces_n, pieces = cv2.connectedComponents(dom.astype(np.uint8), connectivity=8)
    pf = pieces.ravel()
    sources, direct = [], []                           # direct: 그래프 없이 덩어리째 한 겹잎
    has_root = root is not None and root.any()
    if has_root:                                       # 뿌리와 맞닿은 식물 칸 중 뿌리 중심에 가장 가까운 것
        r_s = _shrink(root, s) > 0
        rd = cv2.dilate(r_s.astype(np.uint8), _disk(max(1, int(round(GAP_CM * ppc_s))))) > 0
        cand = np.flatnonzero((rd & fg_s).ravel())
        if len(cand) and r_s.any():
            ry, rx = np.argwhere(r_s).mean(0)
            yy, xx = np.divmod(cand, W)
            sources.append(int(cand[np.argmin((yy - ry) ** 2 + (xx - rx) ** 2)]))
        else:
            has_root = False
    root_piece = pf[sources[0]] if has_root else -1
    far = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3).ravel()
    for p in range(1, pieces_n):
        if p == root_piece:
            continue
        cells = np.flatnonzero(pf == p)
        ids = [int(v) for v in np.unique(flat[cells]) if v > 0]
        if len(ids) <= MAX_LEAFLETS:                   # 떼어 놓은 겹잎 하나 (또는 홑잎)
            if ids:
                direct.append(ids)
            continue
        stem = cells[fg_s.ravel()[cells] & ~core.ravel()[cells]]         # 잎에서 가장 먼 줄기 칸 (잘린 줄기 끝)
        sources.append(int(stem[np.argmax(far[stem])]) if len(stem) else int(cells[0]))
    for q in sources:
        _dijkstra(cost, [q], D, G, pred, lab_s)
        reached = np.isfinite(D) & (src_of < 0)
        src_of[reached] = q
    root_src = sources[0] if has_root else None

    flat = lab_s.ravel()
    in_direct = {v for g in direct for v in g}
    ids = [int(v) for v in np.unique(flat) if v > 0 and v not in in_direct]
    entry, path = {}, {}
    cf = core.ravel()
    for v in ids:
        cells = np.flatnonzero(flat == v)
        cells = cells[np.isfinite(D[cells])]
        if cf[cells].any():                             # 잎 안쪽에 처음 닿은 점 = 잎자루가 붙은 곳
            cells = cells[cf[cells]]
        if not len(cells):
            continue
        e = int(cells[np.argmin(D[cells])])
        entry[v] = e
        p, q = [], pred[e]
        while q >= 0:
            p.append(int(q))
            q = pred[q]
        path[v] = p

    # 4. 다른 소엽으로 가는 길목에 있는 작은 덩어리 = 줄기 마디
    through = set()
    for v, p in path.items():
        on = set(flat[p].tolist()) - {0, v}
        through |= on
    node = {v for v in through if area.get(v, 0) < NODE_CM2}
    leaves = [v for v in entry if v not in node]

    # 3. 갈라지는 점까지 거리로 묶기. 잎자루가 몇 px 폭이면 두 경로가 나란히 다른 픽셀 줄을 타므로, 경로끼리
    #    SAME_CM 안에 있으면 같은 길로 본다 (칸 격자로 근사)
    gcm = {v: G[entry[v]] / ppc_s for v in leaves}
    q = max(1.0, SAME_CM * ppc_s)
    pts = {v: [entry[v]] + path[v] for v in leaves}                     # 잎 → 기점 순서
    cell = {v: [(i // W // q, i % W // q) for i in pts[v]] for v in leaves}
    near = {v: {(int(y) + dy, int(x) + dx) for y, x in cell[v] for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
            for v in leaves}

    def merge_g(a, b):
        """a의 경로를 잎에서 기점 쪽으로 따라가며 b의 경로와 처음 만나는 점의 기점 거리 (cm)."""
        nb = near[b]
        for i, (y, x) in zip(pts[a], cell[a]):
            if (int(y), int(x)) in nb:
                return G[i] / ppc_s
        return 0.0

    def split_d(a, b):
        if src_of[entry[a]] != src_of[entry[b]]:
            return np.inf, np.inf, 0.0
        ga, gb = merge_g(a, b), merge_g(b, a)
        return gcm[a] - ga, gcm[b] - gb, min(ga, gb)

    # 가장 늦게 갈라지는 짝(경로가 가장 길게 겹치는 소엽)과 묶는다: 같은 겹잎 소엽끼리는 잎자루 끝에서,
    # 다른 겹잎과는 그보다 뿌리 쪽 마디에서 갈라진다. 같은 점(TIE_CM 안)에서 갈라지는 짝은 모두 후보,
    # 짝까지 둘 다 PAIR_CM 안일 때만 (혼자 달린 소엽 보호). 가까운 짝부터 묶되 한 묶음은 MAX_LEAFLETS장까지
    pairs = []
    for a in leaves:
        cand = [(split_d(a, b), b) for b in leaves if b != a]
        cand = [(d, b) for d, b in cand if np.isfinite(d[0])]
        if cand:
            gmax = max(d[2] for d, _ in cand)
            pairs += [(max(da, db), a, b) for (da, db, g), b in cand if g >= gmax - TIE_CM and max(da, db) <= PAIR_CM]
    parent = {v: v for v in leaves}
    size = {v: 1 for v in leaves}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for _, a, b in sorted(pairs):
        ra, rb = find(a), find(b)
        if ra != rb and size[ra] + size[rb] <= MAX_LEAFLETS:
            parent[ra] = rb
            size[rb] += size[ra]
    groups = {}
    for v in leaves:
        groups.setdefault(find(v), []).append(v)
    groups = list(groups.values()) + direct

    # 5. 생장점·부스러기: 묶음 전체가 APEX_CM2보다 작으면 뿌리에 이어진 것은 생장점·어린 잎, 아니면 부스러기
    apex, loose = set(), set()
    if root_src is not None:
        for g in groups:
            if sum(area.get(v, 0) for v in g) < APEX_CM2:
                on = all(v in entry and src_of[entry[v]] == root_src for v in g)
                (apex if on else loose).update(g)
        tip = [g for g in groups if len(g) == 1 and g[0] in entry and src_of[entry[g[0]]] == root_src]
        if tip:                                         # 뿌리에서 줄기를 따라 가장 먼 혼자 달린 작은 덩어리 = 원줄기 끝 생장점
            g = max(tip, key=lambda g: gcm.get(g[0], 0.0))
            if area.get(g[0], 0) < APEX_TIP_CM2 and gcm.get(g[0], 0.0) >= max(gcm.values()) - TIE_CM:
                apex.add(g[0])
    groups = [g for g in groups if not set(g) & (apex | loose)]

    # 6. 번호
    def on_root(g):
        return root_src is not None and g[0] in entry and src_of[entry[g[0]]] == root_src

    def junction(g):
        if len(g) == 1:
            return gcm[g[0]]
        return min(split_d(a, b)[2] for i, a in enumerate(g) for b in g[i + 1:])

    if root_src is not None:                           # 뿌리에 이어진 겹잎: 갈라지는 점이 뿌리에서 가까운 순
        groups.sort(key=lambda g: (not on_root(g), junction(g) if on_root(g) else 0.0))
    compound = {v: k for k, g in enumerate(groups, 1) for v in g}
    base_cm = {v: gcm[v] for g in groups if on_root(g) for v in g}
    return {"compound": compound, "node": node, "apex": apex, "loose": loose, "base_cm": base_cm,
            "has_root": root_src is not None}
