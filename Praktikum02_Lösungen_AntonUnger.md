# Praktikum 02

## Aufgabe 1

### Teilaufgabe 01

Fleiss' [Kappa](#Kappa): 0.5608
Cohen's [Kappa](#Kappa) je Paar:
- Anton_Unger vs. Paul_Schauer: 0.5282
- Anton_Unger vs. Yannik_Schwindack: 0.6351
- Paul_Schauer vs. Yannik_Schwindack: 0.5288

Accuracy pro Person (gegen offizielles Label;  unklar' zaehlt als falsch):
- Anton_Unger: 0.3333 (33.3%)
- Paul_Schauer: 0.4333 (43.3%)
- Yannik_Schwindack: 0.4000 (40.0%)

### Teilaufgabe 02

Anonyme Auswertung: 200 Bilder, 5 Annotator*innen

Mehrheit: Gleichstände=36; Accuracy=0.8050 (80.50%)

### Teilaufgabe 03

Accuracy aus Mehreistendscheid:
Accuracy=0.8050 (80.50%)

Accuracy aus [Dawid-Skene](#Dawid-Skene)
[Dawid-Skene](#Dawid-Skene): Accuracy=0.8550 (85.50%)

| annotator  |  tatsächliche Accuracy  | DS-Zuverlässigkeit  |
|---|---|---|
| a  | 0.8800  | 0.7694  |
| b  | 0.6100  | 0.7557  |
| c  | 0.6550  | 0.7327  |
| d  | 0.5800  | 0.7659  |
| e  | 0.4350  | 0.3999  |

Konfussionmatrix annotator:
- a1_annotator_a_konfusion.png
- a1_annotator_b_konfusion.png
- a1_annotator_c_konfusion.png
- a1_annotator_d_konfusion.png
- a1_annotator_e_konfusion.png

### Teilaufgabe 04

#### Eigene Labels

uneinige Labels: a1_uneinigkeit.png
eunig aber falsch: a1_einig_aber_falsch.png

Grund:
- klein und Verpixelt
- nur in Graustufen
- jeder hat anderes Verständnis
- flasche Ground if Truth

Folgen für [Kappa](#kappa--k) als Qualtitätsmaß:
- κ misst Konsistenz zwischen Personen, nicht Korrektheit gegenüber der Wahrheit -> unsere Bewertung ist moderat und ist trotzdem danebenliegen -> Grund alle denselben (falschen) Interpretationsrahmen anwenden

- ein hohes κ ist notwendig, aber nicht hinreichend für korrekte Labels

- es erkennt geteilte, aber falsche Konzepte nicht, und es behandelt einen zufälligen Tippfehler gleich wie eine systematische, inhaltlich nachvollziehbare Grenzfall-Verwechslung, obwohl beides für die Datenqualität sehr unterschiedlich zu werten ist

#### fünf anonymen Annotator*innen

| Annotator | tatsächl. Accuracy | 	DS-Zuverlässigkeit | Differenz |
|---|---|---|---|
|a|	0,880	|0,769	|DS unterschätzt|
|b|	0,610	|0,756	|DS überschätzt stark|
|c|	0,655	|0,733	|DS überschätzt|
|d|	0,580	|0,766	|DS überschätzt am stärksten|
|e|	0,435	|0,400	|DS trifft es gut|

- DS ordnet die Zuverlässigkeit als a ≈ d > b > c ≫ e ein, 
-> tatsächlich ist die Reihenfolge aber a > c > b > d ≫ e

- nur an den Rändern (die beste und die schlechteste Person) liegt Dawid–Skene richtig
- in der Mitte wird die Reihenfolge komplett vertauscht, besonders d wird fast so gut eingeschätzt wie a, ist tatsächlich aber die zweitschlechteste Person

Beispiele von Abweichungen in der Konfusionmatrix:
Verwechslungen [David-Skene](#dawidskene):
- a 
    - 3 mit 0 (0,32)
    - 4 mit 2 (0,25)
- b 
    - 0 mit 6 (0,30)
    - 6 mit 2 (0,20)
- c
    - 2 mit 4 (0,92)
    - 6 mit 0 (1,00)
- d
    - 6 mit 2 (0,27)
    - 7 mit 9 (0,20)
- e
    - 0 mit 6 (0,26)
    - 9 mit 8 (0,20)

Verwechselung Offizel
- a
    - 3 mit 0 (0,15)
    - 4 mit 2 (0,05)
- b
    - 0 mit 6 (0,24)
    - 6 mit 2 (0,19)
- c        
    - 2 mit 4 (1,00)
    - 6 mit 0 (1,00)
- d
    - 6 mit 2 (0,21)
    - 7 mit 9 (0,23)
- e
    - 0 mit 6 (0,17)
    - 9 mit 8 (0,17)

#### Auswertung

Aus der Konfusionsmatrix z.B.a1_aggregation_konfusion.png lässt sich das klassenweise auflösen:

- Deutlich besser: Hemd (0,58 → 0,86), Pullover (0,54 → 0,77) – genau die Klassen, bei denen die Mehrheit stark gestreut war
- Deutlich schlechter: T-Shirt/Top (0,86 → 0,69, neu verwechselt mit Kleid 17 %/Hemd 10 %), Mantel (1,00 → 0,81, neu mit Kleid verwechselt), Stiefelette (0,92 → 0,83, neu mit Sneaker verwechselt)

-> passt zu den überschätzten Annotatorinnen b/c/d: 
- Dawid–Skene gewichtet deren Stimmen stärker als gerechtfertigt.
- b, c, d sich zufällig einig sind (vermutlich weil sie dieselben Klassen ähnlich schwer finden), liest EM das als „Zuverlässigkeit“ statt als „geteilter Fehler“, auf vorher von der Mehrheit korrekt entschiedenen Bildern kann das die Entscheidung kippen

-> das ist die Grundannahme, die DS braucht und die hier verletzt ist: dass die Fehler der Annotatorinnen bedingt auf das wahre Label unabhängig sind. Bei nur 200 Bildern über 10 Klassen (~20 pro Klasse) sind die pro-Klasse-Schätzungen zudem ohnehin wenig stabil

## Aufgabe 2

### Teilaufgabe 01

Daten zu Strategie, Seed, Anzahl Labels, Test-Accuracy, F1 je Klasse, Pool-Indizes, Laufzeit des Trainings und Laufzeit der Auswahl in Sekunden befinden sich in \al_runs.

Aufbau der Json
{
    "strategy": "",
    "seed": 0,
    "n_labels": [ ],
    "test_accuracy": [ ],
    "f1_per_class": [ ],
    "round_indices": [
        [ ],
        ...
    ],
    "train_time_s": [ ],
    "select_time_s": [ ],
}

### Teilaufgabe 02

Die geplottte Lernkurve: a2_lernkurve.png

### Teilaufgabe 03

Der F1-Wert und Differenz zu Random: a2_f1_heatmap.png

### Teilaufgabe 04

Strategien mit Klassenverteilung: a2_klassenverteilung.png

### Teilaufgabe 05

UMAP 2D-Projektion: a2_umap.png

### Teilaufgabe 06

#### Auswertung Lernkurve

| Startegien | besser als Random | anzahl Labels|
|---|---|---|
|Entropy|ja|<60|
|Core-Set|ja|<90|
BADGE|ja|>50|

- Anschich nur BADGE übertrifft Random robust: bei 250 Labels liegt BADGE bei 0,7916 (Spanne 0,7790–0,7990) gegenüber Random bei 0,7658 (0,7505–0,7784) 
- der schlechteste BADGE-Seed liegt damit knapp über dem besten Random-Seed, die Spannweiten überlappen am Ende nicht mehr 
- Entropy (0,7431; 0,7203–0,7605) und Core-Set (0,7524; 0,7466–0,7720) liegen dagegen im Mittel sogar unter Random, mit deutlich überlappender Spannweite – beide bringen also keinen gesicherten Vorteil

- In der Lernkurve trennt sich BADGE schon früh ab: an Seed 0 liegen alle vier Strategien bei 50 Labels identisch bei 0,668 (Cold Start ist ja gleich)
- BADGE zieht ab ~70–90 Labels sichtbar davon, erreicht bei ~150 Labels bereits das Niveau, das Random erst mit vollen 250 Labels erreicht (~0,766), und übertrifft ab ~210–230 Labels sogar den besten Random-Lauf mit vollem Budget
- grob geschätzt spart BADGE hier also etwa 40 % des Label-Budgets gegenüber Random – für Entropy und Core-Set lässt sich das nicht sagen, da sie Random im Mittel gar nicht schlagen

#### Bevorzugte Klasse Entropy

- Entropy fragt mit am meisten Hemd an (~19 % aller Anfragen), dahinter Kleid, Mantel, Pullover und Tasche; am seltensten Sneaker (~2 %) und Stiefelette (~3 %)
- deckt sich fast exakt mit dem Dissens aus Aufgabe 1 (dort war Hemd ebenfalls die strittigste Klasse, mit Streuung zu T-Shirt/Pullover/Kleid/Mantel) und mit der Konfusionsmatrix dort, wo genau diese Klassen sich gegenseitig verwechseln, während Sandale/Sneaker/Stiefelette/Tasche fast immer korrekt gelabelt wurden

Drei häufigste Verwechslungspaare (ungerichtet)aus Praktikum 1:
  	1. T-Shirt/Top <-> Hemd: 196 insgesamt (T-Shirt/Top->Hemd: 101, Hemd->T-Shirt/Top: 95)
  	2. Pullover <-> Hemd: 120 insgesamt (Pullover->Hemd: 39, Hemd->Pullover: 81)
  	3. Pullover <-> Mantel: 117 insgesamt (Pullover->Mantel: 34, Mantel->Pullover: 83)

--> An meisten Hemd abfrage war auch größte verwechselungen aus dem ersten Praktikum.

Trotz der gezielten Mehr-Anfrage wird der F1 der Klassen aber nicht besser, eher das Gegenetil:
- Hemd −0,05, Pullover −0,07, Mantel −0,02 gegenüber Random; nur die beiden am seltensten angefragten Klassen Sandale (+0,01) und Stiefelette (+0,01) legen marginal zu
- mehr Labels auf den unsichersten Bildern haben hier also nicht geholfen, die Klasse besser zu trennen.

#### Versagen [Uncertainty Sampling](#uncertainty-sampling)

- die Bilder, bei denen Entropy anfragt, sind genau die, bei denen schon Menschen sich uneinig sind oder gemeinsam danebenliegen (Aufgabe 1)
- Zusätzlich wählt reines Top-k-Entropy pro Runde oft mehrere sehr ähnliche unsichere Bilder aus derselben Grenzregion, ohne auf Diversität zu achten – das Label-Budget wird also stark auf wenige, schwer lernbare Klassen konzentriert, während andere Klassen unterversorgt bleiben (siehe Klassenverteilung), was der Gesamt-Accuracy und sogar der F1 der bevorzugten Klassen selbst schadet

#### Probleme Auwahl von Core-Set

- Core-Set optimiert reine Abdeckung des Feature-Raums (k-Center-Greedy), unabhängig davon, ob eine Region für die Klassentrennung überhaupt relevant ist
- dadurch gehen fast 20 % des Budgets in die Klasse Tasche – laut UMAP eine eigene, klar abgetrennte Insel, die schon bei Random nahezu perfekt klassifiziert wird (F1 0,91)
- Core-Set „verschwendet“ hier Labels auf eine bereits leichte, aber im Embedding-Raum große/diverse Klasse, während Sneaker (~3 %) und Stiefelette (~5 %) kompakter und in einer gemischten Region kaum bedacht werden
- Entsprechend sinkt F1 für Pullover (−0,07) und Hemd (−0,05) trotz insgesamt mehr Trainingsdaten, weil die Diversitäts-Strategie blind gegenüber Unsicherheit/Klassengrenzen ist

#### Lager der gewählten Bilder

- Random streut sichtbar gleichmäßig über alle Regionen

- Entropys Punkte verdichten sich auffällig im zentralen, überlappenden Cluster aus T-Shirt/Pullover/Mantel/Hemd/Kleid – also genau an den Rändern/Übergängen zwischen diesen Klassen – und meiden die isolierten, klar getrennten Inseln (Hose, Stiefelette/Sandale/Sneaker).

- Core-Set dagegen deckt sichtbar die gesamte Fläche jeder Klasseninsel ab, inklusive der äußeren Ränder von Tasche und dem Schuh-Cluster, statt sich auf die Übergangszonen zu konzentrieren

- BADGE liegt sichtbar dazwischen: spürbare Präsenz im unsicheren Zentralcluster wie bei Entropy, aber ohne dessen Extrem, plus gezieltere (nicht nur flächendeckende) Abdeckung im Schuh-Bereich

-> das passt zu den Antworten oben: Entropy fokussiert zu eng auf Unsicherheits-Grenzen, Core-Set zu breit auf reine Flächenabdeckung unabhängig von Schwierigkeit – BADGE kombiniert beides (Unsicherheits- und Diversitätssignal über das Gradienten-Embedding) und ist deshalb die einzige Strategie, die Random robust schlägt

## Definitionen

### Kappa - κ
Kappa misst die Übereinstimmung über den Zufall hinaus. 
κ = 1 perfekt, : κ = 0 nur zufällig.

FAUSTREGEL:
- κ < 0 : schlecht 
- 0 - 0,2: gering
- 0,21 -0,4:ausreichend 
- 0,41 - 0,6: moderat 
- 0,61 - 0,80: substanziell 
- 0.81 - 1: nahezu perfekt

Cohen's Kappa ist für zwei Personen.
Fleiss' Kappa ist für mehr als zwei Personen.

(VL04, S.22)


### Dawid–Skene

Ziel: Von vielen Stimmen zu einem Label

-> Label und Zuverlässigkeit je Person

Zuverlässige Stimmen zählen mehr (Punktgröße,
schematisch). Nutzt die Konfusionsmatrix der Personen.

(VL04, S.26)

### Strategien

#### Random

#### Entropy

#### Core-Set
Idee: Wähle den unlabeled Punkt, der vom nächsten gelabelten Punkt am weitesten entfernt ist.
(VL05, S19)

#### BADGE

Beide Signale stecken bereits im Gradienten.
Wenn wir den Gradienten direkt als
Repräsentation eines Kandidaten nutzen,
bekommen wir Unsicherheit + Diversität in einer
Größe.
ABER
Das Label ist unbekannt, den echten
Gradienten kennen wir nicht. Lösung: Das
vorhergesagte Label als
Pseudo-Label.
(VL05, S.21)

Ablauf einer Runde:

① Modell trainieren, auf gelabelten Daten L
② gₓ für jedes x ∈ U, Forward-Pass, ŷ = argmax
③ k-means++-Seeding, wählt k Punkte aus allen gₓ
④ Batch labeln, von U nach L verschieben
nächste Runde, bis das Label-Budget aufgebraucht ist

### Uncertainty Sampling
Label Punkte mit unsicherer Vorhersage. Misst,
wie unsicher, nicht warum: Wissenslücke des
Modells oder mehrdeutige Daten.