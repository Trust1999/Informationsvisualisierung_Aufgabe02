# ============================================================
# AUFGABE 2 - ACTIVE LEARNING
# Wird aus praktikum2_starter.py importiert. Der Trainings-Loop selbst bleibt
# dort (vorgegebene Struktur) - diese Datei stellt die drei fehlenden
# Strategien (STRATEGIES) sowie die Auswertung/Abbildungen nach dem Training
# bereit: analyze_active_learning_task2(X_pool, y_pool_np, ...).
# ============================================================
import json
import os
from glob import glob

import numpy as np
import matplotlib.pyplot as plt

from skactiveml.pool import Badge, k_greedy_center, uncertainty_scores

from praktikum2_starter import CLASSES, FixedOutputs, select_random

STRATEGY_ORDER = ["Random", "Entropy", "Core-Set", "BADGE"]


# ---------------------------------------------------------------------------
# Teilaufgabe 1: die drei fehlenden Strategien
# ---------------------------------------------------------------------------
def select_entropy(unlabeled, batch_size, probs, **_):
    """Top-batch_size nach Entropie der Vorhersage (vgl. Aufgabenblatt: scores nur
    fuer probs[unlabeled] berechnen, Rueckgabe-Indizes dann via unlabeled[top]
    wieder auf Pool-Indizes umrechnen)."""
    scores = uncertainty_scores(probs[unlabeled], method="entropy")
    top = np.argsort(-scores)[:batch_size]
    return unlabeled[top]


def select_coreset(unlabeled, batch_size, emb, y, seed, **_):
    """k-Center-Greedy auf dem 64D-Embedding des aktuellen Modells. k_greedy_center
    bekommt (wie RandomSampling) den ganzen Pool emb + den maskierten y-Vektor und
    bestimmt Gelabelt/Ungelabelt selbst ueber die NaN-Eintraege; die Rueckgabe-
    Indizes beziehen sich direkt auf den Pool (kein manuelles Umrechnen noetig)."""
    query_indices, _ = k_greedy_center(emb, y, batch_size=batch_size, random_state=seed)
    return np.asarray(query_indices, dtype=int)


def select_badge(unlabeled, batch_size, probs, emb, y, seed, **_):
    """BADGE ueber den FixedOutputs-Wrapper, exakt wie im Starter-Docstring vorgegeben."""
    badge = Badge(clf_embedding_flag_name="return_embeddings", random_state=seed)
    new = badge.query(np.hstack([emb, probs]), y, clf=FixedOutputs(), fit_clf=False, batch_size=batch_size)
    return np.asarray(new, dtype=int)


STRATEGIES = {"Random": select_random, "Entropy": select_entropy,
              "Core-Set": select_coreset, "BADGE": select_badge}


def _ordered_names(names):
    names = set(names)
    return [n for n in STRATEGY_ORDER if n in names] + sorted(names - set(STRATEGY_ORDER))


# ---------------------------------------------------------------------------
# Auswertung (Teilaufgaben 2-5): wird nach dem Trainings-Loop im Starter
# aufgerufen (dort auch bei --plot_only, dann ohne vorheriges Training).
# ---------------------------------------------------------------------------
def analyze_active_learning_task2(X_pool=None, y_pool_np=None, runs_dir="al_runs", out_dir="output"):
    """Erzeugt alle Aufgabe-2-Ausgaben ausschließlich aus den gespeicherten JSONs."""
    os.makedirs(out_dir, exist_ok=True)
    runs = _load_runs(runs_dir)
    if not runs:
        print(f"Keine AL-Laufdateien in {runs_dir} gefunden - keine Abbildungen erzeugt.")
        return

    # Pool-Labels und UMAP-Koordinaten werden aus den Laufdateien gelesen.
    first_run = next(iter(next(iter(runs.values()))))
    y_pool_np = np.asarray(first_run["pool_labels"], dtype=int)
    proj = np.asarray(first_run["umap_projection"], dtype=float)

    summary = []
    _plot_learning_curves(runs, out_dir, summary)
    _plot_f1_heatmap(runs, out_dir, summary)
    _plot_query_class_distribution(runs, y_pool_np, out_dir)
    _plot_umap(runs, proj, y_pool_np, out_dir)
    _write_summary(summary, out_dir)
    print(f"Aufgabe 2: Abbildungen und Kennzahlen gespeichert in {out_dir}")


def _load_runs(runs_dir):
    runs = {}
    for path in sorted(glob(os.path.join(runs_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        runs.setdefault(data["strategy"], []).append(data)
    return runs


# ---------------------------------------------------------------------------
# Teilaufgabe 2: Lernkurven
# ---------------------------------------------------------------------------
def _plot_learning_curves(runs, out_dir, summary=None):
    names = _ordered_names(runs.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(names))))
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, name in enumerate(names):
        seed_runs = runs[name]
        n_labels = np.asarray(seed_runs[0]["n_labels"])
        accs = np.asarray([r["test_accuracy"] for r in seed_runs])
        mean, mn, mx = accs.mean(0), accs.min(0), accs.max(0)
        c = colors[k]
        ax.plot(n_labels, mean, color=c, label=f"{name} (n={len(seed_runs)})", linewidth=2)
        if name == "Random":
            ax.fill_between(n_labels, mn, mx, color=c, alpha=0.2)
        else:
            ax.plot(n_labels, mn, color=c, linestyle="--", linewidth=1)
            ax.plot(n_labels, mx, color=c, linestyle="--", linewidth=1)
        if summary is not None:
            summary.append(f"{name}: Test-Accuracy bei {n_labels[-1]} Labels = "
                            f"{mean[-1]:.4f} (min={mn[-1]:.4f}, max={mx[-1]:.4f}, n_seeds={len(seed_runs)})")
    ax.set_xlabel("Anzahl Labels"); ax.set_ylabel("Test-Accuracy")
    ax.set_title("Lernkurven: Test-Accuracy über Anzahl Labels")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "a2_lernkurven.png"), dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# Teilaufgabe 3: F1 je Klasse
# ---------------------------------------------------------------------------
def _plot_f1_heatmap(runs, out_dir, summary=None):
    names = _ordered_names(runs.keys())
    f1_mean = {n: np.mean([r["f1_per_class"] for r in runs[n]], axis=0) for n in names}
    f1_matrix = np.array([f1_mean[n] for n in names])
    has_random = "Random" in f1_mean
    diff_matrix = (f1_matrix - f1_mean["Random"][None, :]) if has_random else None

    ncols = 2 if has_random else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 0.5 * len(names) + 2.5), squeeze=False)
    axes = axes[0]

    def draw(ax, mat, title, cmap, vlim, fmt):
        im = ax.imshow(mat, cmap=cmap, vmin=-vlim if cmap == "RdBu_r" else vlim[0],
                        vmax=vlim if cmap == "RdBu_r" else vlim[1], aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    draw(axes[0], f1_matrix, "F1 je Klasse (Mittel über Seeds)", "Blues", (0, 1), ".2f")
    if has_random:
        vmax = max(np.abs(diff_matrix).max(), 1e-6)
        draw(axes[1], diff_matrix, "Differenz F1 zu Random", "RdBu_r", vmax, "+.2f")

    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "a2_f1_heatmap.png"), dpi=150); plt.close(fig)

    if summary is not None:
        for n in names:
            summary.append(f"{n}: F1 je Klasse (Mittel) = " +
                            ", ".join(f"{CLASSES[c]}={f1_mean[n][c]:.2f}" for c in range(10)))


# ---------------------------------------------------------------------------
# Teilaufgabe 4: Klassenverteilung der Anfragen (ohne Cold Start)
# ---------------------------------------------------------------------------
def _plot_query_class_distribution(runs, y_pool_np, out_dir):
    names = _ordered_names(runs.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / max(1, len(names))
    x = np.arange(10)
    for k, name in enumerate(names):
        counts = np.zeros(10)
        for r in runs[name]:
            for round_list in r["round_indices"]:
                idx = np.asarray(round_list, dtype=int)
                cls, c = np.unique(y_pool_np[idx], return_counts=True)
                counts[cls] += c
        total = counts.sum()
        share = counts / total if total else counts
        ax.bar(x + k * width, share, width=width, label=name)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_ylabel("Anteil der angefragten Labels")
    ax.set_title("Klassenverteilung der per AL angefragten Labels (ohne Cold Start, alle Runden/Seeds)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "a2_klassenverteilung.png"), dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# Teilaufgabe 5: UMAP-Projektion des Pools
# ---------------------------------------------------------------------------
def _umap_projection(X_pool, out_dir):
    cache_path = os.path.join(out_dir, "a2_umap_projection.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)
    import umap
    proj = umap.UMAP(random_state=0).fit_transform(X_pool.flatten(1).numpy())
    np.save(cache_path, proj)
    return proj


def _plot_umap(runs, proj, y_pool_np, out_dir):
    names = _ordered_names(runs.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 5.5), squeeze=False)
    axes = axes[0]
    for ax, name in zip(axes, names):
        ax.scatter(proj[:, 0], proj[:, 1], s=3, c="lightgray", linewidths=0)
        seed0 = next((r for r in runs[name] if r["seed"] == 0), None)
        if seed0 is not None and seed0["round_indices"]:
            selected = np.concatenate([np.asarray(r, dtype=int) for r in seed0["round_indices"]])
            ax.scatter(proj[selected, 0], proj[selected, 1], s=10, c=y_pool_np[selected],
                       cmap="tab10", vmin=0, vmax=9, linewidths=0)
        for c in range(10):
            mask = y_pool_np == c
            if mask.any():
                mx, my = np.median(proj[mask, 0]), np.median(proj[mask, 1])
                ax.text(mx, my, CLASSES[c], fontsize=7, ha="center", va="center",
                        bbox=dict(boxstyle="round", fc="white", alpha=0.7, ec="none"))
        ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("UMAP-Projektion des Pools (grau) mit AL-Anfragen von Seed 0 (farbig)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "a2_umap.png"), dpi=150); plt.close(fig)


def _write_summary(lines, out_dir):
    with open(os.path.join(out_dir, "a2_kennzahlen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")