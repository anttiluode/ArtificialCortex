"""Draws spiral_memory.png: the pinned spiral with the four taught listening spots, and forward vs reversed replay."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spiral_memory as S

m, P = S.teach(+1, region=S.RIM)
sh = S.Sheet(+1)
for _ in range(6):
    S.period(sh)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
img = np.where(S.HOLE, np.nan, sh.age.clip(0, 14).astype(float))
ax[0].imshow(img, cmap="magma_r"); ax[0].set_title("Pinned spiral (bright = just fired), hole in the middle")
cols = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
for i, x in enumerate(m):
    y, xx = np.nonzero(x); ax[0].scatter(xx, y, s=30, c=cols[i], label="ABCD"[i])
ax[0].legend(loc="lower left"); ax[0].set_xticks([]); ax[0].set_yticks([])
for k, (d, title) in enumerate(((+1, "Same direction: A B C D, gaps 8 16 10, every turn"),
                                (-1, "Reversed spiral, same spots: D C B A, gaps 11 16 7"))):
    f, P = S.replay(m, d, rotations=4)
    for i, ts in enumerate(f):
        ax[k + 1].vlines(ts, i - 0.4, i + 0.4, color=cols[i], lw=3)
    ax[k + 1].set_yticks(range(4)); ax[k + 1].set_yticklabels(list("ABCD")); ax[k + 1].set_xlabel("tick")
    ax[k + 1].set_title(title)
plt.tight_layout(); plt.savefig("spiral_memory.png", dpi=110)
