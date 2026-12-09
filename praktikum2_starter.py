"""
IVDA 2 - Praktikum 2: Labeling & Active Learning auf Fashion-MNIST
Starter-Skript.

Fest vorgegeben (bitte nicht aendern): Daten, Pool, Cold Start, Modell, Trainingsfunktion.
Alles mit TODO ist eure Aufgabe. Ihr duerft die Struktur frei umbauen.

Aufruf: python praktikum2.py                   Aufgabe 1 und 2
        python praktikum2.py --aufgabe 1       nur Labeling
        python praktikum2.py --aufgabe 2       nur Active Learning
        python praktikum2.py --plot_only       Aufgabe 2 aus JSON ohne Training / Daten-Download

"""
import argparse
import csv
import os
from glob import glob
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.metrics import cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay, f1_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

# scikit-activeml wird erst fuer Aufgabe 2 benoetigt. Aufgabe 1 laeuft auch ohne dieses Paket.
try:
    from skactiveml.base import SkactivemlClassifier
    from skactiveml.pool import (Badge, RandomSampling, k_greedy_center, uncertainty_scores)
except ImportError:
    SkactivemlClassifier = object
    Badge = RandomSampling = k_greedy_center = uncertainty_scores = None


CLASSES = ["T-Shirt/Top", "Hose", "Pullover", "Kleid", "Mantel",
           "Sandale", "Hemd", "Sneaker", "Tasche", "Stiefelette"]
UNKLAR = -1                     # unklar; fuer Mehrheit und Dawid-Skene kein Label
MEAN, STD = 0.2860, 0.3530


# ---------------------------------------------------------------------------
# Daten 
# ---------------------------------------------------------------------------
def load_fmnist(root="./data"):
    """Normierte Tensoren: X_train (60000,1,28,28), y_train, X_test (10000,1,28,28), y_test, dazu die Rohbilder
    des Test-Splits."""
    train = datasets.FashionMNIST(root, train=True, download=True)
    test = datasets.FashionMNIST(root, train=False, download=True)
    normalize = lambda d: ((d.float() / 255 - MEAN) / STD).unsqueeze(1)
    return normalize(train.data), train.targets, normalize(test.data), test.targets, test.data


# ---------------------------------------------------------------------------
# Modell (vorgegeben)
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """3 x (Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2) -> Flatten -> FC 64 (Embedding) -> Dropout -> FC 10 (Logits)."""

    def __init__(self, embedding_dim=64, dropout=0.3, num_classes=10):
        super().__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                                 nn.BatchNorm2d(out_channels), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(
            conv_block(1, 16),     # 28x28x1  -> 14x14x16
            conv_block(16, 32),    # 14x14x16 -> 7x7x32
            conv_block(32, 64),    # 7x7x32   -> 3x3x64
            nn.Flatten())          # -> 576
        self.embed = nn.Sequential(nn.Linear(576, embedding_dim), nn.ReLU())
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embedding_dim, num_classes)

    def forward(self, images, return_embedding=False):
        embedding = self.embed(self.features(images))   # vorletzte Schicht = Embedding (64D)
        logits = self.head(self.dropout(embedding))     # Dropout auf das Embedding, dann FC 64->10; Softmax steckt in F.cross_entropy
        return (logits, embedding) if return_embedding else logits


# ---------------------------------------------------------------------------
# Teil A: Labels zusammenfuehren und aggregieren (vorgegeben)
# ---------------------------------------------------------------------------
def merge_label_csvs(paths, out_csv="labels_alle.csv"):
    """Fuehrt mehrere Label-CSVs zu einer Tabelle zusammen: eine Zeile je Bild, eine Spalte je Annotator*in.
    Akzeptiert die ausgefuellte Vorlage (labels_<kuerzel>.csv mit Spalten nr, index, label; Name aus dem
    Dateinamen) und Dateien mit Spalte "annotator" (annotator_labels/).
    Gibt (namen, bildindizes, labels) zurueck; labels: (n_bilder, n_annotatoren), Werte 0-9, -1 = unklar.
    Bricht ab bei leerem oder ungueltigem Label und wenn nicht alle Annotator*innen dieselben Bilder gelabelt haben."""
    ann = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                lab = r.get("label", "").strip().lower()
                if lab not in [str(c) for c in range(-1, 10)]:
                    raise ValueError(f"{p}: ungueltiges oder leeres Label {lab!r} bei index {r['index']} (erlaubt: 0-9, -1)")
                name = r.get("annotator") or (stem[len("labels_"):] if stem.startswith("labels_") else stem)
                ann.setdefault(name, {})[int(r["index"])] = int(lab)
    names = list(ann)
    items = sorted(set().union(*ann.values()))
    for n in names:
        fehlt = [i for i in items if i not in ann[n]]
        if fehlt:
            raise ValueError(f"{n}: keine Labels fuer die Bilder {fehlt[:5]}{' ...' if len(fehlt) > 5 else ''}")
    labels = np.array([[ann[n][i] for n in names] for i in items])
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index"] + names)
        for i, row in zip(items, labels):
            w.writerow([i] + list(row))
    return names, items, labels


def dawid_skene(labels, K=10, iters=50, smooth=0.01):
    """Dawid & Skene (1979): schaetzt gleichzeitig das wahre Label jedes Bildes und die Zuverlaessigkeit
    jeder annotierenden Person, ohne Ground Truth, per Expectation-Maximization (EM).

    Modell: Jedes Bild i hat eine unbekannte wahre Klasse k (A-priori-Wahrscheinlichkeit prior[k]).
    Annotator*in j vergibt bei wahrer Klasse k das Label l mit Wahrscheinlichkeit pi[j, k, l]
    (Konfusionsmatrix je Annotator*in). Die Annotator*innen entscheiden unabhaengig voneinander.

    Ablauf:
      Start   T = Stimmanteile je Bild (entspricht einer weichen Mehrheitsentscheidung).
      M-Schritt  prior und pi aus den aktuellen Klassenwahrscheinlichkeiten T schaetzen.
      E-Schritt  T neu berechnen: P(wahre Klasse k | Labels von Bild i)
                 ~ prior[k] * Produkt ueber die Annotator*innen j von pi[j, k, Label von j].
      M- und E-Schritt werden iters-mal wiederholt.

    Parameter:
      labels  (n_bilder, n_annotatoren), Werte 0..K-1; -1 = kein Label ("unklar", siehe merge_label_csvs)
              und wird in allen Schritten ignoriert.
      K       Anzahl Klassen.
      iters   Anzahl EM-Iterationen.
      smooth  Pseudo-Zaehlung je Zelle von pi. Verhindert Wahrscheinlichkeit 0 (log(0)), wenn eine Person
              ein Label bei einer wahren Klasse nie vergeben hat.

    Rueckgabe:
      T   (n_bilder, K): geschaetzte Wahrscheinlichkeit je Klasse; T.argmax(1) = geschaetztes Label.
      pi  (n_annotatoren, K, K): geschaetzte Konfusionsmatrix je Annotator*in,
          Zeile = wahre Klasse, Spalte = vergebenes Label; jede Zeile summiert zu 1."""
    n, J = labels.shape

    # Start: Stimmen je Bild und Klasse zaehlen und zu Anteilen normieren (1e-9 vermeidet Division durch 0,
    # falls ein Bild gar kein Label hat).
    T = np.zeros((n, K))
    for j in range(J):
        has_label = labels[:, j] >= 0                                  # nur vorhandene Labels
        T[has_label, labels[has_label, j]] += 1
    T = (T + 1e-9) / (T + 1e-9).sum(1, keepdims=True)

    for _ in range(iters):
        # M-Schritt: Klassenhaeufigkeit und Konfusionsmatrizen aus den weichen Labels T schaetzen.
        prior = T.mean(0)                                  # erwarteter Anteil jeder Klasse
        pi = np.full((J, K, K), smooth)
        for j in range(J):
            has_label = labels[:, j] >= 0
            for k in range(K):
                # Spalte k: erwartete Anzahl Bilder je wahrer Klasse, denen Annotator*in j das Label k gab
                pi[j][:, k] += (T[has_label] * (labels[has_label, j] == k)[:, None]).sum(0)
            pi[j] /= pi[j].sum(1, keepdims=True)           # Zeilen normieren: P(Label | wahre Klasse)

        # E-Schritt: Posterior der wahren Klasse je Bild, im Log-Raum gegen numerischen Unterlauf.
        logT = np.log(prior)[None, :].repeat(n, 0)
        for j in range(J):
            has_label = labels[:, j] >= 0
            logT[has_label] += np.log(pi[j][:, labels[has_label, j]]).T       # log P(Label von j | wahre Klasse k) fuer alle k
        T = np.exp(logT - logT.max(1, keepdims=True))      # stabil exponieren
        T /= T.sum(1, keepdims=True)                       # je Bild zu Wahrscheinlichkeiten normieren
    return T, pi


def show_images(raw, ids, titles=None, path=None, ncols=6):
    """Zeigt Bilder des Test-Splits als Raster.
    raw: Rohbilder (z. B. raw_test aus load_fmnist), ids: Bildindizes im Test-Split,
    titles (optional): ein Titel je Bild, z. B. offizielles Label und eure Labels.
    path gesetzt: Abbildung als Datei speichern, sonst anzeigen."""
    import matplotlib.pyplot as plt
    ids = list(ids)
    titles = titles or [f"#{i}" for i in ids]
    nrows = max(1, -(-len(ids) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.8 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i, t in zip(axes.flat, ids, titles):
        ax.imshow(raw[i].numpy(), cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=7)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)   # Ausgabeordner anlegen, falls er fehlt
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Teil B: Active Learning (vorgegeben)
# ---------------------------------------------------------------------------

POOL_SIZE, INIT_PER_CLASS, BATCH, ROUNDS, STEPS = 10_000, 5, 20, 10, 200
SEEDS = tuple(range(5))           # 0-4 fuer alle Strategien (gepaarter Vergleich)


def make_pool(n_train=60_000):
    """Fester Pool: 10.000 Bilder aus dem offiziellen Train-Split (fuer alle Gruppen gleich)."""
    return np.random.default_rng(0).choice(n_train, POOL_SIZE, replace=False)


def cold_start(y_pool, rng):
    """Zieht 5 Bilder je Klasse aus dem Pool (Indizes relativ zum Pool). rng = np.random.default_rng(seed)."""
    return np.concatenate([rng.choice(np.where(y_pool == c)[0], INIT_PER_CLASS, replace=False) for c in range(10)])


def train_model(X, y, idx, steps=STEPS, seed=0, batch_size=64, lr=1e-3, weight_decay=0.01):
    """Trainiert ein neues SmallCNN von Grund auf auf den gelabelten Bildern und gibt es im eval-Modus zurueck.

    X, y        Bilder und Labels des Pools (Tensoren)
    idx         Pool-Indizes der gelabelten Bilder; nur diese werden zum Training benutzt
    steps       feste Zahl an Gradientenschritten (200), unabhaengig davon, wie viele Bilder gelabelt sind.
                Es gibt keine Epochen, keinen Validierungs-Split und kein Early Stopping: Val-Labels wuerden
                Budget kosten. Bewertet wird das Modell nach dem letzten Schritt.
    seed        legt Startgewichte, Dropout-Masken und die Reihenfolge der Batches fest
                (im Loop: 1000 * Seed des Laufs + Runde)."""
    torch.manual_seed(seed)                     # Startgewichte und Dropout reproduzierbar
    model = SmallCNN()                          # immer neu: nichts aus der vorigen Runde uebernehmen
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)   # Lernrate konstant
    rng = np.random.default_rng(seed)           # eigener Generator fuer die Auswahl der Batches
    model.train()                               # Dropout an, BatchNorm nutzt die Statistik des Batches
    for _ in range(steps):
        # Je Schritt 64 gelabelte Bilder ohne Zuruecklegen ziehen, unabhaengig von den vorigen Schritten; bei weniger als 64 gelabelten Bildern alle.
        batch = torch.as_tensor(rng.choice(idx, min(batch_size, len(idx)), replace=False))
        loss = F.cross_entropy(model(X[batch]), y[batch])
        opt.zero_grad()      # alte Gradienten loeschen (PyTorch addiert sie sonst auf)
        loss.backward()      # berechnet per Backpropagation den Gradienten
        opt.step()           # Parameter mit AdamW aktualisieren        
    return model.eval()                         

@torch.no_grad()
def predict(model, X, batch_size=2000):
    """Gibt (probs, emb) zurueck: Wahrscheinlichkeiten (n, 10) und Embeddings h(x) (n, 64)."""
    probs, emb = [], []
    for start in range(0, len(X), batch_size):
        logits, z = model(X[start:start + batch_size], return_embedding=True)
        probs.append(F.softmax(logits, 1))
        emb.append(z)
    return torch.cat(probs).numpy(), torch.cat(emb).numpy()


def y_masked(y_pool, labeled):
    """scikit-activeml-Konvention: Labels nur fuer die gelabelten Bilder (labeled = Pool-Indizes), sonst NaN.
    scikit-activeml kennt keine getrennten Listen fuer gelabelte und ungelabelte Daten. Stattdessen bekommt
    jede Strategie den ganzen Pool X und dazu einen Vektor y gleicher Laenge, in dem fehlende Labels mit NaN
    markiert sind. Die Strategien waehlen nur unter den Bildern mit NaN aus;
    """
    y = np.full(len(y_pool), np.nan)
    y[labeled] = y_pool[labeled]
    return y


class FixedOutputs(SkactivemlClassifier):
    """Wrapper fuer skactiveml.pool.Badge. Badge erwartet einen scikit-activeml-Klassifikator und ruft intern
    clf.predict_proba(X, return_embeddings=True) auf, um Wahrscheinlichkeiten und Embeddings h(x) zu bekommen.
    Das SmallCNN ist kein solcher Klassifikator. Deshalb rechnet ihr probs und emb wie sonst mit predict() und
    uebergebt sie als Spalten von X; FixedOutputs gibt sie unveraendert zurueck.

        badge = Badge(clf_embedding_flag_name="return_embeddings", random_state=seed)
        new = badge.query(np.hstack([emb, probs]), y, clf=FixedOutputs(), fit_clf=False, batch_size=batch_size)

    - np.hstack([emb, probs]): je Bild erst die 64 Embedding-Werte, dann die 10 Wahrscheinlichkeiten
    - clf_embedding_flag_name="return_embeddings": Name des Arguments, mit dem predict_proba die Embeddings liefert
    - fit_clf=False: das Modell ist schon trainiert, Badge soll es nicht neu anpassen
    - y = y_masked(...): NaN = ungelabelt; Badge waehlt nur unter diesen Bildern"""

    def __init__(self, emb_dim=64, classes=np.arange(10), missing_label=np.nan):
        super().__init__(classes=classes, missing_label=missing_label)
        self.emb_dim = emb_dim

    def fit(self, X, y, sample_weight=None):
        return self

    def predict_proba(self, X, return_embeddings=False):
        probs, emb = X[:, self.emb_dim:], X[:, :self.emb_dim]
        return (probs, emb) if return_embeddings else probs

"""
 Strategien. Alle bekommen dieselben Argumente:
   unlabeled        ungelabelte Pool-Indizes 
   batch_size       Zahl der anzufragenden Bilder 
   probs, emb       Vorhersagen (n_pool, 10) und Embeddings h(x) (n_pool, 64) des aktuellen Modells auf dem Pool
   y                y_masked(...): Label der gelabelten Bilder, sonst NaN
   seed             Seed fuer die Bibliothek
   
 Rueckgabe: batch_size Indizes in den Pool (Werte zwischen 0 und 9999).
 Achtung: Berechnet ihr Scores nur fuer probs[unlabeled], gehoert scores[i] zum Pool-Bild unlabeled[i].
 Die besten Positionen top = np.argsort(-scores)[:batch_size] muesst ihr deshalb noch umrechnen:
 Pool-Indizes = unlabeled[top].
 Nutzt die Funktionen aus scikit-activeml (https://pypi.org/project/scikit-activeml/).
"""
def select_random(unlabeled, batch_size, emb, y, seed, **_):
    return np.asarray(RandomSampling(random_state=seed).query(emb, y, batch_size=batch_size))


def select_entropy(unlabeled, batch_size, probs, **_):
    """Waehlt die 20 Bilder mit groesster Entropie aus den ungelabelten Bildern."""
    scores = uncertainty_scores(probs[unlabeled], method="entropy")
    top = np.argsort(-scores, kind="stable")[:batch_size]
    return np.asarray(unlabeled[top], dtype=int)


def select_coreset(unlabeled, batch_size, emb, y, seed, **_):
    """Waehlt per k-Center-Greedy im 64D-Embedding moeglichst diverse Bilder."""
    new, _ = k_greedy_center(emb, y, batch_size=batch_size, random_state=seed)
    return np.asarray(new, dtype=int)


def select_badge(unlabeled, batch_size, probs, emb, y, seed, **_):
    """BADGE kombiniert Unsicherheit und Diversitaet ueber Gradient-Embeddings."""
    badge = Badge(clf_embedding_flag_name="return_embeddings", random_state=seed)
    data = np.hstack([emb, probs])
    new = badge.query(data, y, clf=FixedOutputs(), fit_clf=False,
                      batch_size=batch_size)
    return np.asarray(new, dtype=int)


STRATEGIES = {"Random": select_random, "Entropy": select_entropy, "Core-Set": select_coreset,
              "BADGE": select_badge}


# ---------------------------------------------------------------------------
# Aufgabe 1: Auswertung der drei eigenen und fuenf anonymen Labeldateien
# ---------------------------------------------------------------------------

def validate_label_files(paths, expected_count, expected_indices=None):
    """Prueft vor merge_label_csvs() Anzahl, doppelte Indizes, leere Werte und Bildliste.

    Bei den eigenen Labels wird die Bildliste anhand der Indizes aus
    labels_vorlage.csv geprueft, damit alle dieselben Bilder bearbeiten.
    """
    expected = None if expected_indices is None else set(expected_indices)
    for path in paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"index", "label"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: Spalten 'index' und 'label' fehlen")
            rows = list(reader)
        ids = []
        for row in rows:
            try:
                idx = int(row["index"].strip())
                lab = int(row["label"].strip())
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}: ungueltiger Bildindex oder fehlendes Label: {row}") from exc
            if not 0 <= idx < 10000 or lab not in range(-1, 10):
                raise ValueError(f"{path}: ungueltiger Index/Label: {row}")
            ids.append(idx)
        if len(rows) != expected_count or len(set(ids)) != len(ids):
            raise ValueError(f"{path}: erwartet {expected_count} unterschiedliche Bilder, gefunden {len(rows)} Zeilen")
        if expected is not None and set(ids) != expected:
            raise ValueError(f"{path}: Bildindizes stimmen nicht mit labels_vorlage.csv ueberein")


def majority_vote(labels, rng):
    """Waehlt pro Bild die haeufigste gueltige Stimme (0..9).

    Unklar (-1) ist keine Stimme. Gibt es mehrere gleich haeufige Klassen,
    waehlt derselbe Generator rng (Seed 0) zufaellig eine davon. Bei Bildern
    ganz ohne gueltige Stimme wird ein Fehler gemeldet.
    """
    voted, ties = [], 0
    for row in labels:
        valid = row[row >= 0]
        if len(valid) == 0:
            raise ValueError("Mehrheitsentscheid: Ein Bild hat keine gueltige Stimme")
        counts = np.bincount(valid, minlength=10)
        candidates = np.flatnonzero(counts == counts.max())
        ties += len(candidates) > 1
        voted.append(int(rng.choice(candidates)))
    return np.asarray(voted, dtype=int), int(ties)


def annotator_matrix(y_true, labels):
    """Zeilennormierte tatsaechliche Konfusionsmatrix (10 x 11).

    Spalte 0 zeigt -1 (unklar); danach folgen 0..9. Diese zusaetzliche Spalte
    stellt sicher, dass unklare Antworten nicht aus dem Nenner verschwinden.
    """
    all_labels = [-1] + list(range(10))
    cm = confusion_matrix(y_true, labels, labels=all_labels, normalize="true")
    return cm[1:, :]  # die wahre Klasse ist nie -1


def render_heatmaps(estimated, actual, annotator, path):
    """Zeigt pro anonymer Person Dawid-Skene-Schaetzung und Ground Truth nebeneinander."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    columns = [str(x) for x in range(10)]
    for ax, matrix, heading, xlabels in (
        (axes[0], estimated, "Dawid-Skene: geschaetzte Konfusionsmatrix", columns),
        (axes[1], actual, "Tatsaechlich gegen offizielles Label", ["-1"] + columns),
    ):
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(xlabels)), xlabels)
        ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel("Vergebenes Label (-1 = unklar)")
        ax.set_ylabel("Wahre Klasse")
        ax.set_title(heading)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = float(matrix[i, j])
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.55 else "#18315b", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=.80, label="Anteil")
    fig.suptitle(f"Annotator*in {annotator}: Konfusionsmatrizen", fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_consensus_heatmaps(true, majority, ds, path):
    """Vergleicht die zeilennormierten Konfusionsmatrizen von Mehrheit und Dawid-Skene."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for ax, labels, title in zip(axes, (majority, ds), ("Mehrheitsentscheid", "Dawid-Skene")):
        cm = confusion_matrix(true, labels, labels=list(range(10)), normalize="true")
        display = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
        display.plot(ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=45,
                     colorbar=False, im_kw={"vmin": 0, "vmax": 1})
        ax.set_title(title)
        ax.set_xlabel("Aggregiertes Label")
        ax.set_ylabel("Offizielles Label")
    fig.suptitle("Aggregation der fuenf anonymen Annotator*innen")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confusions(matrix, min_count=1):
    """Fasst die drei groessten Fehler einer Person ohne korrekte Diagonale zusammen."""
    data = np.asarray(matrix).copy()
    np.fill_diagonal(data, 0)
    pairs = sorted(((int(data[i, j]), int(i), int(j))
                    for i in range(10) for j in range(10) if i != j and data[i, j] >= min_count),
                   reverse=True)
    return [{"offiziell": CLASSES[i], "vergeben": CLASSES[j], "anzahl": n}
            for n, i, j in pairs[:3]]


def analyze_labeling(output_dir, inputs_dir, data_root="./data"):
    """Loest Aufgabe 1.1 bis 1.4 und speichert alle Ergebnisse im Ausgabeordner.

    1. Zusammenfuehren und Fleiss/Cohen-Kappa plus Accuracy der drei Personen.
    2. Mehrheit mit Seed-0-Zufallsentscheidung bei Gleichstand auf 200 Bildern.
    3. Dawid-Skene, Accuracies, Zuverlaessigkeiten, alle Konfusions-Heatmaps.
    4. PNGs fuer Dissens und einstimmige, aber falsche Labels sowie Kennzahlen,
       konkrete Fehlervergleiche als JSON/Textbericht.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Nur der Test-Split wird fuer Aufgabe 1 benoetigt. Train-Daten werden nicht geladen.
    test_set = datasets.FashionMNIST(root=data_root, train=False, download=True)
    y_test = np.asarray(test_set.targets)
    raw_test = test_set.data

    with open(inputs_dir / "labels_vorlage.csv", newline="", encoding="utf-8-sig") as f:
        template = list(csv.DictReader(f))
    if len(template) != 30 or {int(row["nr"]) for row in template} != set(range(1, 31)):
        raise ValueError("labels_vorlage.csv ist nicht der erwartete Bogen mit 30 Bildern")
    expected_ids = [int(row["index"]) for row in template]
    # Dateinamen labels_Vorname_Nachname.csv und labels_PersonA.csv werden beide erkannt.
    # labels_vorlage.csv ist keine ausgefuellte Datei und wird ausgeschlossen.
    own_paths = sorted(p for p in inputs_dir.glob("labels_*.csv")
                       if p.name != "labels_vorlage.csv")
    if len(own_paths) != 3:
        raise ValueError(f"Genau drei eigene Labeldateien (labels_*.csv) erwartet, gefunden: {[p.name for p in own_paths]}")
    anonymous_paths = sorted((inputs_dir / "annotator_labels").glob("*.csv"))
    if len(anonymous_paths) != 5:
        raise ValueError("Genau fuenf anonyme Label-CSVs erwartet")
    validate_label_files(own_paths, 30, expected_ids)
    validate_label_files(anonymous_paths, 200)

    print("\n" + "=" * 72 + "\nAUFGABE 1 - LABELING\n" + "=" * 72)
    own_names, own_ids, own_labels = merge_label_csvs(
        [str(p) for p in own_paths], str(output_dir / "labels_personen_zusammen.csv"))
    own_true = y_test[own_ids]
    # Fleiss erwartet Kategorie-Zaehltabellen (n, n_kategorien),
    # daher -1 -> 0 und die Klassen 0..9 -> 1..10 verschieben.
    count_table, _ = aggregate_raters(own_labels + 1, n_cat=11)
    fleiss = float(fleiss_kappa(count_table))
    pairwise = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pairwise[f"{own_names[i]}-{own_names[j]}"] = float(
                cohen_kappa_score(own_labels[:, i], own_labels[:, j],
                                  labels=list(range(-1, 10))))
    accuracies = {name: float(np.mean(own_labels[:, j] == own_true))
                  for j, name in enumerate(own_names)}
    disagree_mask = np.any(own_labels != own_labels[:, [0]], axis=1)
    unanimous_wrong_mask = (~disagree_mask) & (own_labels[:, 0] != own_true)
    nr_by_idx = {int(row["index"]): int(row["nr"]) for row in template}

    def image_titles(mask):
        """Bildtitel mit Vornamen aus labels_Vorname_Nachname.csv (oder PersonA)."""
        idxs = np.flatnonzero(mask)
        ids = [own_ids[i] for i in idxs]
        titles = []
        for i in idxs:
            title = (f"Nr. {nr_by_idx[own_ids[i]]} (Index {own_ids[i]})\n"
                     f"Offiziell: {CLASSES[own_true[i]]}")
            for j, full_name in enumerate(own_names):
                firstname = full_name.split("_")[0]
                lab = own_labels[i, j]
                lab_text = "-1 (unklar)" if lab == -1 else CLASSES[lab]
                title += f"\n{firstname}: {lab_text}"
            titles.append(title)
        return ids, titles

    for mask, filename in ((disagree_mask, "1_dissens_personen.png"),
                           (unanimous_wrong_mask, "1_einig_aber_falsch.png")):
        ids, titles = image_titles(mask)
        if ids:
            show_images(raw_test, ids, titles=titles, path=str(output_dir / filename), ncols=5)
        else:
            fig, ax = plt.subplots(figsize=(7, 2))
            ax.text(.5, .5, "Keine entsprechenden Bilder vorhanden", ha="center", va="center")
            ax.axis("off")
            fig.savefig(output_dir / filename, dpi=150)
            plt.close(fig)

    print("\nEigene Labels (30 Bilder)")
    print(f"Fleiss' Kappa: {fleiss:.4f}")
    for pair, score in pairwise.items():
        print(f"Cohen's Kappa {pair}: {score:.4f}")
    for name, acc in accuracies.items():
        print(f"Accuracy {name}: {acc:.1%}")
    print(f"Dissens: {disagree_mask.sum()} Bilder; einig aber falsch: {unanimous_wrong_mask.sum()} Bilder")

    anonymous_names, anon_ids, anon_labels = merge_label_csvs(
        [str(p) for p in anonymous_paths], str(output_dir / "labels_anonym_zusammen.csv"))
    anonymous_true = y_test[anon_ids]
    majority, n_ties = majority_vote(anon_labels, np.random.default_rng(0))
    T, pi = dawid_skene(anon_labels)
    ds = T.argmax(axis=1)
    majority_acc = float(np.mean(majority == anonymous_true))
    ds_acc = float(np.mean(ds == anonymous_true))
    render_consensus_heatmaps(anonymous_true, majority, ds,
                              output_dir / "1_mehrheit_vs_dawid_skene.png")
    annotator_results = {}
    for j, name in enumerate(anonymous_names):
        estimated = pi[j]
        actual = annotator_matrix(anonymous_true, anon_labels[:, j])
        estimated_reliability = float(np.diag(estimated).mean())
        actual_acc = float(np.mean(anon_labels[:, j] == anonymous_true))
        path = f"1_konfusionsmatrizen_{name}.png"
        render_heatmaps(estimated, actual, name, output_dir / path)
        # Eine Zuverlaessigkeit als mittlere Diagonale gewichtet die Klassen gleich.
        # Die gesamte Accuracy dagegen gewichtet die tatsaechlichen Klassenhaeufigkeiten.
        true_counts = confusion_matrix(anonymous_true, anon_labels[:, j],
                                       labels=list(range(-1, 10)))
        wrong_ds = ds != anonymous_true
        adopted = int(np.sum(wrong_ds & (anon_labels[:, j] == ds)))
        # Schaetzung und empirische Konfusionsmatrix unterscheiden sich auch
        # deshalb, weil DS die wahren Labels nicht kennt und -1 ignoriert.
        difference = np.abs(estimated - actual[:, 1:])
        ranked = np.argsort(difference.ravel())[::-1][:5]
        largest_differences = [
            {"wahre_klasse": CLASSES[int(v // 10)],
             "vergeben": CLASSES[int(v % 10)],
             "geschaetzt": float(estimated.ravel()[v]),
             "tatsaechlich": float(actual[:, 1:].ravel()[v]),
             "absolute_abweichung": float(difference.ravel()[v])}
            for v in ranked
        ]
        annotator_results[name] = {
            "geschaetzte_zuverlaessigkeit_mittel_diagonale": estimated_reliability,
            "tatsaechliche_accuracy": actual_acc,
            "unklar_anzahl": int(np.sum(anon_labels[:, j] == -1)),
            "geschaetzte_konfusionsmatrix_10x10": estimated.tolist(),
            "tatsaechliche_konfusionsmatrix_10x11_mit_unklar": actual.tolist(),
            "groesste_verwechslungen": top_confusions(true_counts[1:, 1:]),
            "groesste_abweichungen_schaetzung_tatsaechlich": largest_differences,
            "von_dawid_skene_uebernommene_fehler_anzahl": adopted,
            "heatmap": path,
        }

    majority_wrong_ds_right = np.flatnonzero((majority != anonymous_true) & (ds == anonymous_true))
    ds_wrong_majority_right = np.flatnonzero((ds != anonymous_true) & (majority == anonymous_true))
    both_wrong = np.flatnonzero((ds != anonymous_true) & (majority != anonymous_true))
    opposite = np.flatnonzero(ds != majority)
    compare_rows = []
    for i in opposite:
        compare_rows.append({
            "index": int(anon_ids[i]), "offiziell": int(anonymous_true[i]),
            "mehrheit": int(majority[i]), "dawid_skene": int(ds[i]),
            "annotator_labels": {name: int(anon_labels[i, j]) for j, name in enumerate(anonymous_names)},
            "mehrheit_richtig": bool(majority[i] == anonymous_true[i]),
            "dawid_skene_richtig": bool(ds[i] == anonymous_true[i]),
        })

    print("\nAnonyme Annotator*innen (200 Bilder)")
    print(f"Mehrheit: Accuracy {majority_acc:.1%}, Gleichstaende {n_ties}")
    print(f"Dawid-Skene: Accuracy {ds_acc:.1%}")
    print(f"{'Annotator':<15} {'DS-Zuverlaessigkeit':>20} {'Tatsaechliche Accuracy':>23}")
    for name, details in annotator_results.items():
        print(f"{name:<15} {details['geschaetzte_zuverlaessigkeit_mittel_diagonale']:>20.3f} "
              f"{details['tatsaechliche_accuracy']:>23.3f}")
    print(f"Dawid-Skene richtig / Mehrheit falsch: {len(majority_wrong_ds_right)}")
    print(f"Mehrheit richtig / Dawid-Skene falsch: {len(ds_wrong_majority_right)}")

    metrics = {
        "aufgabe_1": {
            "eigene_labels": {
                "annotator_namen": own_names, "anzahl_bilder": len(own_ids),
                "fleiss_kappa": fleiss, "cohen_kappa_paare": pairwise,
                "accuracy_je_person": accuracies,
                "anzahl_dissens": int(disagree_mask.sum()),
                "anzahl_einig_aber_falsch": int(unanimous_wrong_mask.sum()),
                "dissens_indices": [int(own_ids[i]) for i in np.flatnonzero(disagree_mask)],
                "einig_aber_falsch_indices": [int(own_ids[i]) for i in np.flatnonzero(unanimous_wrong_mask)],
                "unklar_counts": {name: int(np.sum(own_labels[:, j] == -1))
                                  for j, name in enumerate(own_names)},
            },
            "anonyme_labels": {
                "anzahl_bilder": len(anon_ids), "anzahl_gleichstaende": n_ties,
                "accuracy_mehrheitsentscheid": majority_acc,
                "accuracy_dawid_skene": ds_acc,
                "annotatoren": annotator_results,
                "dawid_skene_richtig_mehrheit_falsch_anzahl": len(majority_wrong_ds_right),
                "mehrheit_richtig_dawid_skene_falsch_anzahl": len(ds_wrong_majority_right),
                "beide_falsch_anzahl": len(both_wrong),
                "unterschiedliche_konsenslabels": compare_rows,
                "dawid_skene_voraussetzungen": [
                    "Annotator*innen vergeben Labels bedingt auf die wahre Klasse unabhaengig voneinander.",
                    "Jede Person hat eine ueber die Bilder stabile klassenspezifische Konfusionsmatrix.",
                    "Die EM-Schaetzung kann lokale Optima und Verzerrungen durch gemeinsame Fehler haben.",
                ],
            },
        }
    }
    (output_dir / "kennzahlen.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nErgebnisse gespeichert in: {output_dir.resolve()}")
    return metrics



# ---------------------------------------------------------------------------
# Aufgabe 2: Pool-based Active Learning
# ---------------------------------------------------------------------------

def al_filename(strategy, seed):
    """Eindeutiger Dateiname je Strategie und Seed."""
    slug = strategy.lower().replace("-", "_").replace(" ", "_")
    return f"{slug}_seed{seed}.json"


def write_json(path, data):
    """Schreibt JSON atomar, damit abgebrochene Vorgaenge keine halben Dateien hinterlassen."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def validate_run(data, name, seed):
    """Prueft vor der Plot-Auswertung, ob ein vollstaendiger AL-Lauf vorliegt."""
    if data.get("strategie") != name or data.get("seed") != seed:
        raise ValueError(f"Falsche Strategie/Seed in JSON: {name}, {seed}")
    if data.get("anzahl_labels") != [50 + 20 * r for r in range(ROUNDS + 1)]:
        raise ValueError(f"Falsche Labelbudgets in {name}, Seed {seed}")
    if len(data.get("test_accuracy", [])) != ROUNDS + 1:
        raise ValueError(f"Nicht genau 11 Accuracy-Werte: {name}, Seed {seed}")
    if len(data.get("f1_je_klasse", [])) != len(CLASSES):
        raise ValueError(f"Nicht genau 10 F1-Werte: {name}, Seed {seed}")
    selected = data.get("gewaehlte_pool_indizes", [])
    if len(selected) != ROUNDS or any(len(x) != BATCH for x in selected):
        raise ValueError(f"Nicht 10 x 20 Auswahlindizes: {name}, Seed {seed}")
    if len(data.get("trainingszeiten_s", [])) != ROUNDS + 1:
        raise ValueError(f"Trainingszeiten unvollstaendig: {name}, Seed {seed}")
    if len(data.get("auswahlzeiten_s", [])) != ROUNDS:
        raise ValueError(f"Auswahlzeiten unvollstaendig: {name}, Seed {seed}")
    chosen = np.asarray(selected).flatten()
    if len(set(map(int, chosen))) != ROUNDS * BATCH or np.any(chosen < 0) or np.any(chosen >= POOL_SIZE):
        raise ValueError(f"Pool-Indizes ungueltig oder doppelt: {name}, Seed {seed}")
    if len(data.get("cold_start_pool_indizes", [])) != 50:
        raise ValueError(f"Cold Start nicht gespeichert: {name}, Seed {seed}")
    if set(chosen).intersection(data["cold_start_pool_indizes"]):
        raise ValueError(f"AL hat ein Cold-Start-Bild erneut gewaehlt: {name}, Seed {seed}")


def run_active_learning(X_pool, y_pool, X_test, y_test, output_dir):
    """Fuehrt alle 4 Strategien × 5 Seeds × 11 Trainingslaeufe nach Starter durch.

    Pool-Labels werden nur fuer Cold Start, bereits gelabelte Beispiele und die
    nachtraegliche Analyse der angefragten Klassen eingesehen; nie zur Auswahl
    bei noch ungelabelten Bildern. Nach *jedem* vollstaendigen Seed-Lauf wird
    sofort eine JSON-Datei geschrieben.
    """
    y_np = y_pool.numpy()
    y_test_np = y_test.numpy()
    al_dir = output_dir / "al_lauefe"
    al_dir.mkdir(parents=True, exist_ok=True)
    for name, strategy in STRATEGIES.items():
        for seed in SEEDS:
            print(f"\n--- {name}, Seed {seed} ---", flush=True)
            rng = np.random.default_rng(seed)
            labeled = cold_start(y_np, rng)
            cold = labeled.copy()
            rec = {
                "strategie": name,
                "seed": int(seed),
                "anzahl_labels": [],
                "test_accuracy": [],
                "f1_je_klasse": [],
                "cold_start_pool_indizes": cold.tolist(),
                "gewaehlte_pool_indizes": [],
                "trainingszeiten_s": [],
                "auswahlzeiten_s": [],
            }
            for r in range(ROUNDS + 1):
                t0 = time.perf_counter()
                model = train_model(X_pool, y_pool, labeled, seed=1000 * seed + r)
                train_s = time.perf_counter() - t0
                rec["trainingszeiten_s"].append(float(train_s))
                # Offizieller Test-Split: nur fuer Evaluation, niemals fuer Auswahl oder Training.
                test_probs, _ = predict(model, X_test)
                test_pred = test_probs.argmax(axis=1)
                acc = float((test_pred == y_test_np).mean())
                rec["anzahl_labels"].append(int(len(labeled)))
                rec["test_accuracy"].append(acc)
                print(f"  {len(labeled):3d} Labels: Test-Accuracy={acc:.4f}, "
                      f"Training={train_s:.1f} s", flush=True)
                if r == ROUNDS:
                    rec["f1_je_klasse"] = [float(v) for v in f1_score(
                        y_test_np, test_pred, labels=np.arange(10), average=None,
                        zero_division=0)]
                    break
                # Vorhersage des aktuellen Modells auf allen Pool-Bildern fuer Auswahl.
                # Pool-Labels der noch ungelabelten Bilder gehen NICHT in den Aufruf ein.
                t0 = time.perf_counter()
                probs, emb = predict(model, X_pool)
                unlabeled = np.setdiff1d(np.arange(POOL_SIZE), labeled)
                new = np.asarray(strategy(
                    unlabeled=unlabeled, batch_size=BATCH, probs=probs, emb=emb,
                    y=y_masked(y_np, labeled), seed=1000 * seed + r), dtype=int)
                if (new.shape != (BATCH,) or len(np.unique(new)) != BATCH
                        or not np.isin(new, unlabeled).all()):
                    raise ValueError(f"{name} / Seed {seed}, Runde {r}: ungueltige Auswahl")
                choice_s = time.perf_counter() - t0
                rec["auswahlzeiten_s"].append(float(choice_s))
                rec["gewaehlte_pool_indizes"].append(new.tolist())
                labeled = np.concatenate((labeled, new))
                print(f"    Auswahl {BATCH} Bilder in {choice_s:.1f} s", flush=True)
            validate_run(rec, name, seed)
            filename = al_dir / al_filename(name, seed)
            write_json(filename, rec)
            print(f"Gespeichert: {filename}", flush=True)


def save_pool_projection(X_pool, y_pool, pool, output_dir):
    """Berechnet die vorgeschriebene Pixel-UMAP genau einmal und speichert sie als JSON.

    In --plot_only wird dieser Cache gelesen, also weder UMAP neu berechnet
    noch der Fashion-MNIST-Datensatz geladen. Die Labels dienen nur der
    NACHtraeglichen Einfaerbung und Auswertung, nicht dem AL-Verfahren.
    """
    import umap
    target = output_dir / "pool_projektion.json"
    if target.exists():
        print(f"Vorhandene Pool-Projektion wird weiterverwendet: {target}")
        return
    print("\nBerechne eine gemeinsame UMAP-Projektion fuer 10.000 Pool-Bilder ...", flush=True)
    coords = umap.UMAP(random_state=0).fit_transform(X_pool.flatten(1).numpy())
    write_json(target, {
        "quelle": "umap.UMAP(random_state=0).fit_transform(X_pool.flatten(1).numpy())",
        "pool_indizes_im_train_split": np.asarray(pool, dtype=int).tolist(),
        "umap_koordinaten": np.asarray(coords, dtype=float).tolist(),
        "pool_klassen": y_pool.numpy().astype(int).tolist(),
    })
    print(f"UMAP-Projektion gespeichert: {target}")


def load_al_results(output_dir):
    """Laedt alle 20 JSON-Laufergebnisse und die einmal gespeicherte Projektion."""
    runs = {}
    for name in STRATEGIES:
        for seed in SEEDS:
            path = output_dir / "al_lauefe" / al_filename(name, seed)
            if not path.is_file():
                raise FileNotFoundError(f"AL-Lauf fehlt: {path}. Erst Voll-Lauf ausfuehren.")
            item = json.loads(path.read_text(encoding="utf-8"))
            validate_run(item, name, seed)
            runs[(name, seed)] = item
    projection_path = output_dir / "pool_projektion.json"
    if not projection_path.is_file():
        raise FileNotFoundError(f"UMAP-Cache fehlt: {projection_path}. Erst Voll-Lauf ausfuehren.")
    projection = json.loads(projection_path.read_text(encoding="utf-8"))
    xy = np.asarray(projection["umap_koordinaten"], dtype=float)
    classes = np.asarray(projection["pool_klassen"], dtype=int)
    if xy.shape != (POOL_SIZE, 2) or classes.shape != (POOL_SIZE,):
        raise ValueError("UMAP-Cache hat falsche Form (erwartet 10000 × 2 und 10000 Labels)")
    return runs, xy, classes


def plot_active_learning(output_dir):
    """Erzeugt alle AL-Plots und Kennzahlen ausschliesslich aus den JSON-Dateien."""
    runs, xy, classes = load_al_results(output_dir)
    names = list(STRATEGIES)
    budgets = np.arange(50, 251, 20)
    colors = dict(zip(names, plt.get_cmap("tab10").colors[:len(names)]))
    out = output_dir
    out.mkdir(parents=True, exist_ok=True)

    # 2.2 Accuracy ueber das Label-Budget, Random: Min-Max Flaeche,
    # die anderen: zwei gestrichelte Min-/Max-Linien in derselben Farbe.
    fig, ax = plt.subplots(figsize=(10, 6))
    acc_summary = {}
    for name in names:
        samples = np.asarray([runs[(name, seed)]["test_accuracy"] for seed in SEEDS])
        avg, lo, hi = samples.mean(0), samples.min(0), samples.max(0)
        acc_summary[name] = {"mittel": avg.tolist(), "minimum": lo.tolist(), "maximum": hi.tolist()}
        ax.plot(budgets, avg, marker="o", lw=2, color=colors[name], label=name)
        if name == "Random":
            ax.fill_between(budgets, lo, hi, color=colors[name], alpha=0.16, label="Random: Min–Max")
        else:
            ax.plot(budgets, lo, ls="--", lw=1, color=colors[name], alpha=0.65)
            ax.plot(budgets, hi, ls="--", lw=1, color=colors[name], alpha=0.65)
    ax.set(title="Active Learning: Test-Accuracy nach Label-Budget",
           xlabel="Anzahl gelabelter Bilder", ylabel="Test-Accuracy")
    ax.set_xticks(budgets)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out / "2_lernkurven.png", dpi=180)
    plt.close(fig)

    # 2.3 F1 pro Klasse ueber die Seeds gemittelt + F1-Differenz zu Random.
    f1 = np.asarray([[runs[(name, seed)]["f1_je_klasse"] for seed in SEEDS]
                     for name in names], dtype=float).mean(axis=1)
    difference = f1 - f1[names.index("Random")][None, :]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), constrained_layout=True)
    im = axes[0].imshow(f1, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axes[0].set_title("F1 je Klasse nach 250 Labels (Mittelwert ueber 5 Seeds)")
    fig.colorbar(im, ax=axes[0], shrink=0.82, label="F1")
    lim = max(0.01, float(np.max(np.abs(difference))))
    im2 = axes[1].imshow(difference, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
    axes[1].set_title("F1-Differenz zu Random (Strategie − Random)")
    fig.colorbar(im2, ax=axes[1], shrink=0.82, label="Δ F1")
    for ax in axes:
        ax.set_xticks(np.arange(len(CLASSES)), labels=CLASSES, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(names)), labels=names)
        for i in range(len(names)):
            for j in range(len(CLASSES)):
                val = f1[i,j] if ax is axes[0] else difference[i,j]
                ax.text(j, i, f"{val:.2f}" if ax is axes[0] else f"{val:+.2f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if (ax is axes[0] and val < 0.45) else "black")
    fig.savefig(out / "2_f1_heatmaps.png", dpi=180)
    plt.close(fig)

    # 2.4 Angefragte Klassen: kein Cold Start, alle 5 Seeds und 10 Runden.
    counts = {}
    for name in names:
        idx = np.array([i for seed in SEEDS for batch in
                        runs[(name, seed)]["gewaehlte_pool_indizes"] for i in batch], dtype=int)
        counts[name] = np.bincount(classes[idx], minlength=10).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8), sharey=True)
    for ax, name in zip(axes.flat, names):
        ax.bar(range(10), counts[name], color=colors[name])
        ax.axhline((len(SEEDS) * ROUNDS * BATCH) / 10, ls="--", color="gray", alpha=0.65)
        ax.set_title(f"{name} (insgesamt 1000 Anfragen)")
        ax.set_xticks(range(10), labels=CLASSES, rotation=45, ha="right")
        ax.set_ylabel("Anzahl ausgewaehlter Bilder")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Klassenverteilung der neu angefragten Labels (ohne Cold Start)")
    fig.tight_layout()
    fig.savefig(out / "2_klassenverteilung.png", dpi=180)
    plt.close(fig)

    # 2.5 Gemeinsame Pixel-UMAP fuer alle Strategien, markiert Seed-0-Anfragen.
    median = np.array([np.median(xy[classes == c], axis=0) for c in range(10)])
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        ax.scatter(xy[:, 0], xy[:, 1], s=3, c="#b5b5b5", alpha=0.35,
                   linewidths=0, rasterized=True, zorder=1)
        selected = np.array([i for batch in runs[(name, 0)]["gewaehlte_pool_indizes"]
                             for i in batch], dtype=int)
        ax.scatter(xy[selected, 0], xy[selected, 1], s=21,
                   c=classes[selected], cmap="tab10", vmin=-0.5, vmax=9.5,
                   alpha=0.95, edgecolors="white", linewidths=0.25,
                   zorder=3)
        for c, (cx, cy) in enumerate(median):
            ax.text(cx, cy, CLASSES[c], size=8, weight="bold", ha="center", va="center",
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1),
                    zorder=4)
        ax.set_title(f"{name} – 200 neue Anfragen, Seed 0")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.suptitle("Pixel-UMAP: gesamter Pool (grau) und AL-Auswahl nach Klasse (farbig)")
    fig.savefig(out / "2_umap_anfragen.png", dpi=180)
    plt.close(fig)

    # Zahlen fuer Abnahme, einschliesslich gepaartem Vergleich mit Random.
    random_mean = np.asarray(acc_summary["Random"]["mittel"])
    random_max = np.asarray(acc_summary["Random"]["maximum"])
    random_final = float(random_mean[-1])
    compare = {}
    for name in names:
        means = np.asarray(acc_summary[name]["mittel"])
        exceeds = np.flatnonzero(means > random_mean)
        above_random_range = np.flatnonzero(means > random_max)
        matches_random_final = np.flatnonzero(means >= random_final)
        paired = np.array([np.array(runs[(name, seed)]["test_accuracy"])
                          - np.array(runs[("Random", seed)]["test_accuracy"])
                           for seed in SEEDS])
        compare[name] = {
            "besser_als_random_mittel_ab_labels": (int(budgets[exceeds[0]]) if len(exceeds) else None),
            "oberhalb_random_max_ab_labels": (int(budgets[above_random_range[0]]) if len(above_random_range) else None),
            "erreicht_random_mittel_bei_250_ab_labels": (int(budgets[matches_random_final[0]]) if len(matches_random_final) else None),
            "gepaarte_accuracy_differenz_zu_random_mittel": paired.mean(0).tolist(),
        }
    summary = {
        "anzahl_seeds": len(SEEDS), "seeds": list(SEEDS),
        "label_budgets": budgets.tolist(),
        "accuracy": acc_summary,
        "f1_je_klasse_mittel": {n: dict(zip(CLASSES, f1[i].tolist())) for i,n in enumerate(names)},
        "f1_differenz_zu_random": {n: dict(zip(CLASSES, difference[i].tolist())) for i,n in enumerate(names)},
        "ausgewaehlte_klassen_ueber_alle_seeds": {n: dict(zip(CLASSES, counts[n])) for n in names},
        "vergleich_zu_random": compare,
        "laufzeiten_s": {name: {
            "training": float(sum(sum(runs[(name, seed)]["trainingszeiten_s"]) for seed in SEEDS)),
            "auswahl_inkl_vorhersage": float(sum(sum(runs[(name, seed)]["auswahlzeiten_s"]) for seed in SEEDS)),
        } for name in names}
    }
    write_json(out / "2_kennzahlen.json", summary)
    print("\nAus Aufgabe-2-JSONs erstellt:")
    print("  2_lernkurven.png, 2_f1_heatmaps.png, 2_klassenverteilung.png,")
    print("  2_umap_anfragen.png, 2_kennzahlen.json")
    for name in names:
        print(f"  {name:9s}: Accuracy bei 250 Labels = {acc_summary[name]['mittel'][-1]:.4f}, "
              f"Random-Spannweite = [{acc_summary['Random']['minimum'][-1]:.4f}, "
              f"{acc_summary['Random']['maximum'][-1]:.4f}]")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Praktikum 2: Labeling und Active Learning")
    parser.add_argument("--data", default="./data", help="Fashion-MNIST wird nach ./data geladen")
    parser.add_argument("--aufgabe", choices=("1", "2", "alle"), default="alle",
                        help="Standard: Aufgabe 1 und 2")
    parser.add_argument("--plot_only", action="store_true",
                        help="Aufgabe 2 aus den gespeicherten JSON-Dateien, ohne Training")
    args = parser.parse_args()
    output = Path("output")
    output.mkdir(exist_ok=True)
    if args.plot_only:
        if args.aufgabe == "1":
            parser.error("--plot_only gilt fuer Aufgabe 2, nicht Aufgabe 1")
        plot_active_learning(output)
        return
    # CPU-Betrieb ohne GPU ist vorgeschrieben; passende Threadzahl kann ueber
    # TORCH_NUM_THREADS optional reduziert werden.
    num_threads = int(os.environ.get("TORCH_NUM_THREADS", min(8, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, num_threads))
    if args.aufgabe in ("1", "alle"):
        analyze_labeling(output, Path(__file__).resolve().parent, args.data)
    if args.aufgabe in ("2", "alle"):
        if RandomSampling is None:
            raise ImportError("scikit-activeml fehlt. Installiere requirements.txt.")
        X_train, y_train, X_test, y_test, _ = load_fmnist(args.data)
        pool = make_pool(len(X_train))
        X_pool, y_pool = X_train[pool], y_train[pool]
        run_active_learning(X_pool, y_pool, X_test, y_test, output)
        save_pool_projection(X_pool, y_pool, pool, output)
        plot_active_learning(output)


if __name__ == "__main__":
    main()
