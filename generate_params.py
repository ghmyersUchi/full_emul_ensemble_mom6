#!/usr/bin/env python3
"""Generate randomly sampled T/S values for the ensemble. Just a CSV, nothing else."""
import csv
import random

N = 50
random.seed(42)
show_plots_of_var_dists = False

rows = []
# with open("ensemble_params.csv", "w", newline="") as f:
#     w = csv.writer(f)
#     w.writerow(["member", "ISOMIP_T_SUR", "ISOMIP_S_SUR", "ISOMIP_T_BOT", "ISOMIP_S_BOT", "BED_SEED"])
#     for i in range(N):
#         row = [
#             i,
#             round(random.uniform(-1.9, 1.0), 4),   # T_sur
#             round(random.uniform(33.0, 34.0), 4),  # S_sur
#             round(random.uniform(0.0, 2.0), 4),    # T_bot
#             round(random.uniform(34.3, 34.7), 4),  # S_bot
#             random.randrange(2**128),              # BED_SEED
#         ]
#         rows.append(row)
#         w.writerow(row)

with open("ensemble_params.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["member", "BED_SEED"])
    for i in range(N):
        row = [
            i,
            random.randrange(2**128),              # BED_SEED
            ] # random.randrange(2**128),              # SPONGE_SEED
        rows.append(row)
        w.writerow(row)

print(f"Wrote {N} rows to ensemble_params.csv")

if show_plots_of_var_dists:
    import matplotlib.pyplot as plt
    names = ["ISOMIP_T_SUR", "ISOMIP_S_SUR", "ISOMIP_T_BOT", "ISOMIP_S_BOT", "BED_SEED"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for j, (ax, name) in enumerate(zip(axes.flat, names), start=1):
        ax.hist([r[j] for r in rows], bins=10)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig("ensemble_param_dists.png", dpi=150)
    print("Saved figure to ensemble_param_dists.png")
