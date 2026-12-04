# ============================================================
# AUFGABE 1 - LABELING
# Offizielle Labels werden direkt aus y_test (Fashion-MNIST Test-Split) gelesen.
# ============================================================
import os
from glob import glob
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, accuracy_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

# Vorgegebene Funktionen aus dem Starter
from praktikum2_starter import merge_label_csvs, dawid_skene, show_images

# Speicherort der Labels
GROUP_LABEL_FILES = sorted(glob("labels_*.csv"))
# Vorlagen, automatisch erzeugte Sammeldateien und (falsch benannte) anonyme
# Annotator-Dateien nicht als eigene Gruppen-Annotator-Dateien einlesen.
GROUP_LABEL_FILES = [
    p for p in GROUP_LABEL_FILES
    if os.path.basename(p).lower() not in {"labels_alle.csv", "labels_vorlage.csv"}
    and "vorlage" not in os.path.basename(p).lower()
    and "template" not in os.path.basename(p).lower()
    and "annotator" not in os.path.basename(p).lower()
]
ANNOTATOR_GLOB = "annotator_labels/*.csv"


def _load_raw_test(root="./data"):
    """Lädt die rohen (unnormierten) Test-Bilder
    (z. B. wenn run_labeling_task1 direkt mit --aufgabe 1 aufgerufen wird)."""
    from torchvision import datasets
    return datasets.FashionMNIST(root, train=False, download=True).data


def majority_vote(labels, seed=0):
    """Mehrheit; -1 (unklar) wird bei der Stimmauszählung ignoriert; Gleichstände
    zufällig mit einem einzigen, festen Generator fuer alle Bilder."""
    labels = np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    result = np.full(labels.shape[0], -1, dtype=int)
    ties = 0
    for i, row in enumerate(labels):
        valid = row[row >= 0]
        if not len(valid):
            continue
        counts = np.bincount(valid, minlength=10)
        winners = np.flatnonzero(counts == counts.max())
        if len(winners) > 1:
            ties += 1
        result[i] = rng.choice(winners)
    return result, ties


def reliability_from_pi(pi):
    return float(np.mean(np.diag(pi)))


def confusion_matrix_10x11(y_true, y_pred):
    """Zeilen: offizielle Klassen 0..9; Spalten: Labels -1..9; zeilennormiert."""
    cm = np.zeros((10, 11), dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    for true_class in range(10):
        mask = y_true == true_class
        n = mask.sum()
        if n:
            for col, pred_class in enumerate(range(-1, 10)):
                cm[true_class, col] = np.sum(y_pred[mask] == pred_class) / n
    return cm


def plot_heatmap(cm, title, path, x_labels=None, y_labels=None):
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    x_labels = x_labels if x_labels is not None else list(range(-1, 10))
    y_labels = y_labels if y_labels is not None else list(range(10))
    ax.set_xticks(np.arange(len(x_labels))); ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(y_labels))); ax.set_yticklabels(y_labels)
    ax.set_xlabel("Vergebenes Label"); ax.set_ylabel("Offizielle Klasse"); ax.set_title(title)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            v = cm[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else "black")
    fig.colorbar(im, ax=ax, label="Anteil"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pair(cm1, cm2, title1, title2, path):
    """Zwei Konfusionsmatrizen nebeneinander. Die Achsenbeschriftung richtet sich
    nach der tatsächlichen Spaltenzahl von cm (10 für pi[j], 11 für die
    Matrizen mit der Spalte 'unklar'), statt sie fest auf 11 anzunehmen."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, cm, title in zip(axes, (cm1, cm2), (title1, title2)):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(title); ax.set_xlabel("Aggregiertes/vergebenes Label"); ax.set_ylabel("Offizielle Klasse")
        x_labels = list(range(-1, 10)) if cm.shape[1] == 11 else list(range(cm.shape[1]))
        ax.set_xticks(range(cm.shape[1])); ax.set_xticklabels(x_labels, rotation=45)
        ax.set_yticks(range(cm.shape[0])); ax.set_yticklabels(range(cm.shape[0]))
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                v = cm[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run_labeling_task1(dataset_targets, out_dir="output", raw_images=None):
    """dataset_targets: y_test (Labels in Original-Reihenfolge des Fashion-MNIST Test-Splits).
    raw_images: optional die rohen (unnormierten) Testbilder (raw_test aus load_fmnist);
    falls nicht übergeben, werden sie bei Bedarf selbst nachgeladen."""
    os.makedirs(out_dir, exist_ok=True)
    targets = np.asarray(dataset_targets, dtype=int)

    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(str(msg))

    log("\n" + "=" * 60 + "\nAUFGABE 1 - LABELING\n" + "=" * 60)

    # Drei Gruppenannotator*innen (30 Bilder)
    names30, indices30_list, labels30 = merge_label_csvs(
        GROUP_LABEL_FILES, out_csv=os.path.join(out_dir, "labels_alle_gruppe.csv"))
    indices30 = np.asarray(indices30_list, dtype=int)
    labels30 = np.asarray(labels30, dtype=int)
    official30 = targets[indices30]

    # Fleiss: -1 in eigene Kategorie verschieben, Klassen 0..9 ebenfalls um 1 verschieben
    ratings, _ = aggregate_raters(labels30 + 1)
    log("\n--- Gruppenlabels ---")
    log(f"Fleiss' Kappa: {fleiss_kappa(ratings, method='fleiss'):.4f}")
    log("Cohen's Kappa je Paar:")
    for i in range(len(names30)):
        for j in range(i + 1, len(names30)):
            log(f"  {names30[i]} vs. {names30[j]}: {cohen_kappa_score(labels30[:, i], labels30[:, j]):.4f}")
    log("Accuracy pro Person (gegen offizielles Label; 'unklar' zaehlt als falsch):")
    for j, name in enumerate(names30):
        # Kein Filter auf gueltige Labels: -1 ist nie gleich einem offiziellen Label
        # 0..9 und zaehlt dadurch automatisch als falsch, wie im Aufgabenblatt gefordert.
        acc = accuracy_score(official30, labels30[:, j])
        log(f"  {name}: {acc:.4f} ({acc * 100:.1f}%)")

    # --- Teilaufgabe 4: Bilder bei Uneinigkeit / Einigkeit-aber-falsch ------
    # Kurze Kürzel (P1, P2, ...) statt der vollen Namen im Titel, damit der Titel
    # bei show_images() (feste, schmale Subplot-Breite) nicht abgeschnitten wird
    # oder ueberlappt; die Zuordnung wird einmal im Log ausgegeben.
    short_names = [f"P{k + 1}" for k in range(len(names30))]

    # Legende für die Zuordnung der Kürzel
    legend_text = " | ".join(f"{s} = {n}" for s, n in zip(short_names, names30))

    log("Legende: " + legend_text)
    disagree_ids, disagree_titles = [], []
    agree_wrong_ids, agree_wrong_titles = [], []
    for i, idx in enumerate(indices30):
        row = labels30[i]
        title = f"offiz.: {official30[i]}  " + " ".join(f"{s}={l}" for s, l in zip(short_names, row))
        if len(set(row.tolist())) > 1:
            disagree_ids.append(int(idx)); disagree_titles.append(title)
        elif row[0] != official30[i]:
            agree_wrong_ids.append(int(idx)); agree_wrong_titles.append(title)

    if disagree_ids or agree_wrong_ids:
        if raw_images is None:
            raw_images = _load_raw_test()
    if disagree_ids:
        show_images(raw_images, disagree_ids, disagree_titles,
                    path=os.path.join(out_dir, "a1_uneinigkeit.png"))
        log(f"\n{len(disagree_ids)} Bild(er) mit Uneinigkeit -> a1_uneinigkeit.png")
    else:
        log("\nKeine Bilder mit Uneinigkeit gefunden.")
    if agree_wrong_ids:
        show_images(raw_images, agree_wrong_ids, agree_wrong_titles,
                    path=os.path.join(out_dir, "a1_einig_aber_falsch.png"))
        log(f"{len(agree_wrong_ids)} Bild(er) einig-aber-falsch -> a1_einig_aber_falsch.png")
    else:
        log("Keine Bilder gefunden, bei denen ihr euch einig seid, aber vom offiziellen Label abweicht.")

    # Anonyme fünf Annotator*innen (200 Bilder)
    anon_files = sorted(glob(ANNOTATOR_GLOB))
    if not anon_files:
        log(f"\nKeine anonymen Dateien gefunden unter {ANNOTATOR_GLOB}; Teil 2/3 übersprungen.")
        _write_log(log_lines, out_dir)
        return
    anon_names, indices200_list, labels200 = merge_label_csvs(anon_files, out_csv=os.path.join(out_dir, "labels_alle_annotatoren.csv"))
    indices200 = np.asarray(indices200_list, dtype=int)
    labels200 = np.asarray(labels200, dtype=int)
    official200 = targets[indices200]
    log(f"\n--- Anonyme Auswertung: {len(indices200)} Bilder, {len(anon_names)} Annotator*innen ---")

    majority, ties = majority_vote(labels200, seed=0)
    # Auch hier kein Filter: -1 zaehlt als falsch (koennte nur auftreten, wenn
    # fuer ein Bild ALLE Annotator*innen unklar gewaehlt haben).
    mv_acc = accuracy_score(official200, majority)
    log(f"Mehrheit: Gleichstände={ties}; Accuracy={mv_acc:.4f} ({mv_acc*100:.2f}%)")

    T, pi = dawid_skene(labels200)
    ds_labels = T.argmax(axis=1)
    ds_acc = accuracy_score(official200, ds_labels)
    log(f"Dawid-Skene: Accuracy={ds_acc:.4f} ({ds_acc*100:.2f}%)")

    for j, name in enumerate(anon_names):
        actual = labels200[:, j]
        actual_acc = accuracy_score(official200, actual)
        est = reliability_from_pi(pi[j])
        log(f"\n{name}: tatsächliche Accuracy={actual_acc:.4f}; DS-Zuverlässigkeit={est:.4f}")
        plot_pair(pi[j], confusion_matrix_10x11(official200, actual),
                  f"{name} - Dawid-Skene pi", f"{name} - annotiert vs. offiziell",
                  os.path.join(out_dir, f"a1_{name}_konfusion.png"))

    plot_pair(confusion_matrix_10x11(official200, majority),
             confusion_matrix_10x11(official200, ds_labels),
             "Mehrheitsentscheid vs. offiziell", "Dawid-Skene vs. offiziell",
             os.path.join(out_dir, "a1_aggregation_konfusion.png"))
    log(f"\nAuswertung und Heatmaps gespeichert in: {out_dir}")
    _write_log(log_lines, out_dir)


def _write_log(lines, out_dir):
    """Alle ausgegebenen Kennzahlen zusaetzlich als Textdatei im Ausgabeordner
    ablegen (gefordert laut Abgabe-Checkliste: 'alle Abbildungen und Kennzahlen
    landen in einem Ausgabeordner')."""
    with open(os.path.join(out_dir, "a1_kennzahlen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")