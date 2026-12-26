"""The spiral memory sheet. Predictions in PREDICTIONS.md (written before building).
python spiral_memory.py --pilot     quick look      python spiral_memory.py     all tests -> results.json
"""
import json
import sys
from pathlib import Path

import numpy as np

N, R0, REF = 121, 10, 12          # sheet size, hole radius, refractory ticks
NR, TH = 2, 2                     # neighbourhood: a disk of radius 2; fire if at least 2 excited neighbours (rounder fronts than 4-neighbour; 3 let fronts erode from their ends and die)
DISK = [(dy, dx) for dy in range(-NR, NR + 1) for dx in range(-NR, NR + 1) if 0 < dy*dy + dx*dx <= NR*NR]
C = N // 2
yy, xx = np.mgrid[:N, :N]
RAD = np.hypot(yy - C, xx - C)
HOLE = RAD < R0
INNER = (RAD >= R0) & (RAD < R0 + 6)
OUTER = (RAD >= 40) & (RAD < 46)
OFFS = [0, 8, 24, 34]             # taught onsets within one rotation: gaps 8, 16, 10
WIN = 2                           # a listener counts cells excited within the last WIN updates


class Sheet:
    def __init__(self, direction=+1):
        self.s = np.zeros((N, N), int)          # 0 rest, 1 excited, 2..REF+1 refractory
        ray = (yy >= C) & (yy < C + 2) & (xx >= C + R0)
        self.s[ray] = 1
        block = (yy >= C + 2) & (yy < C + 2 + NR + 1) & (xx >= C + R0) if direction > 0 else (yy < C) & (yy >= C - NR - 1) & (xx >= C + R0)   # refractory on one side: the wave can only go the other way
        self.s[block] = 2
        self.s[HOLE] = 0
        self.age = np.full((N, N), 99)          # updates since last excitation
        self.age[self.s == 1] = 0
        self.k = 0                              # ticks
        self.n = 0                              # updates done

    def update(self):
        s = self.s
        ex = (s == 1)
        p = np.pad(ex.astype(int), NR)
        cnt = sum(p[NR + dy:NR + dy + N, NR + dx:NR + dx + N] for dy, dx in DISK)
        nb = cnt >= TH
        new = np.where(s >= 1, s + 1, 0)
        new[new > REF + 1] = 0
        new[(s == 0) & nb & ~HOLE] = 1
        self.s = new
        self.age = np.where(new == 1, 0, self.age + 1)
        self.n += 1

    def tick(self, slow=1.0):
        """One tick. A sheet s times slower updates floor((k+1)/s) - floor(k/s) times (0 or 1 for s >= 1)."""
        due = int(np.floor((self.k + 1)/slow)) - int(np.floor(self.k/slow))
        for _ in range(due):
            self.update()
        self.k += 1


def period(sh, slow=1.0, probe=(C, C + R0 + 1)):
    """Ticks between successive excitations of one rim cell."""
    t = []
    while len(t) < 3:
        before = sh.s[probe]
        sh.tick(slow)
        if sh.s[probe] == 1 and before != 1:
            t.append(sh.k)
    return t[2] - t[1]


def teach(direction=+1, slow=1.0, region=INNER, warm=6):
    sh = Sheet(direction)
    P = None
    for _ in range(warm):
        P = period(sh, slow)
    # align to the moment the reference rim cell fires, then snapshot fronts at the taught offsets
    probe = (C, C + R0 + 1)
    while True:
        before = sh.s[probe]
        sh.tick(slow)
        if sh.s[probe] == 1 and before != 1:
            break
    masks, t0 = [], sh.k
    for off in OFFS:
        while sh.k - t0 < off:
            sh.tick(slow)
        masks.append((sh.s == 1) & region)
    return masks, P


def replay(masks, direction=+1, slow=1.0, rotations=12, warm=6):
    sh = Sheet(direction)
    for _ in range(warm):
        P = period(sh, slow)
    fires = [[] for _ in masks]
    last = [-99]*len(masks)
    for _ in range(int(rotations*P)):
        sh.tick(slow)
        live = sh.age < WIN
        for i, m in enumerate(masks):
            if m.sum() and (live & m).sum() > 0.5*m.sum() and sh.k - last[i] > 5:
                fires[i].append(sh.k); last[i] = sh.k
    return fires, P


def cycles(fires, order):
    """Gaps between consecutive listeners in the given order, one list per rotation (starting at order[0])."""
    out = []
    for t in fires[order[0]]:
        seq, ok = [t], True
        for j in order[1:]:
            nxt = [x for x in fires[j] if x > seq[-1]]
            if not nxt:
                ok = False; break
            seq.append(nxt[0])
        if ok:
            out.append(list(np.diff(seq)))
    return out


def summary(fires, P):
    fw = cycles(fires, [0, 1, 2, 3]); bw = cycles(fires, [3, 2, 1, 0])
    def mode(c):
        if not c:
            return None, 0
        tup = [tuple(int(v) for v in x) for x in c]
        best = max(set(tup), key=tup.count)
        return list(best), tup.count(best)/len(tup)
    return dict(period=P, fires=[len(f) for f in fires], forward=mode(fw), backward=mode(bw))


RIM = (RAD >= R0) & (RAD < R0 + 2)


def overlap_sweep(radii):
    """Best overlap of reversed fronts with forward-taught masks, per mask, in 2-cell bands at each radius."""
    out = {}
    for r in radii:
        band = (RAD >= r) & (RAD < r + 2)
        m, P = teach(+1, region=band)
        sh = Sheet(-1)
        for _ in range(6):
            period(sh)
        best = [0.0]*4
        for _ in range(2*P):
            sh.tick(); live = sh.age < WIN
            for i, x in enumerate(m):
                if x.sum():
                    best[i] = max(best[i], float((live & x).sum()/x.sum()))
        out[r] = best
    return out


def rotated(masks, seed):
    rng = np.random.default_rng(seed)
    out = []
    for m in masks:
        a = rng.uniform(0, 2*np.pi)
        y, x = np.nonzero(m)
        yr = np.rint(C + (y - C)*np.cos(a) - (x - C)*np.sin(a)).astype(int)
        xr = np.rint(C + (y - C)*np.sin(a) + (x - C)*np.cos(a)).astype(int)
        r = np.zeros_like(m); r[np.clip(yr, 0, N - 1), np.clip(xr, 0, N - 1)] = True
        out.append(r & ~HOLE)
    return out


def main():
    if "--pilot" not in sys.argv:
        res = {}
        for name, reg in (("inner", INNER), ("rim", RIM), ("outer", OUTER)):
            m, P = teach(+1, region=reg)
            res[name] = dict(sizes=[int(x.sum()) for x in m], forward=summary(*replay(m, +1)), reversed=summary(*replay(m, -1)))
            print(name, res[name], flush=True)
        res["reverse_overlap_by_radius"] = overlap_sweep(range(R0, R0 + 36, 3))
        print("overlap", res["reverse_overlap_by_radius"], flush=True)
        res["cooling"] = {}
        for slow in (1.5, 2.0):
            m, Pc = teach(+1, slow=slow, region=RIM)
            f = summary(*replay(m, +1))
            res["cooling"][slow] = dict(taught_period=Pc, replay=f)
            print("cold", slow, Pc, f, flush=True)
        res["rotated_masks"] = []
        m, P = teach(+1, region=INNER)
        for seed in range(5):
            res["rotated_masks"].append(summary(*replay(rotated(m, seed), +1)))
        print("rotated", res["rotated_masks"], flush=True)
        sh = Sheet(+1); sh.s[:] = 0; sh.age[:] = 99
        fires = [0]*4
        for _ in range(12*64):
            sh.tick(); live = sh.age < WIN
            for i, x in enumerate(m):
                fires[i] += int((live & x).sum() > 0.5*x.sum())
        res["no_spiral_fires"] = fires
        print("no spiral", fires)
        Path("results.json").write_text(json.dumps(res, indent=1, default=float))
        return
    if "--pilot" in sys.argv:
        m, P = teach(+1)
        print("taught period", P, "mask sizes", [int(x.sum()) for x in m])
        print("forward replay", summary(*replay(m, +1)))
        print("reversed replay", summary(*replay(m, -1)))
        return


if __name__ == "__main__":
    main()
