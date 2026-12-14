import os
import numpy as np
from PIL import Image
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import optuna
from optuna.samplers import QMCSampler   # Unser zugewiesener Algorithmus

optuna.logging.set_verbosity(optuna.logging.WARNING)
# Warum? Optuna gibt sonst sehr viele Nachrichten aus – wir reduzieren auf Warnungen

# ── Pfade ────────────────────────────────────────────────────────────────────
DATA_DIR  = 'project/data'                      # Relativer Pfad vom Home-Ordner
TRAIN_DIR = os.path.join(DATA_DIR, 'train')     # Trainingsbilder
TEST_DIR  = os.path.join(DATA_DIR, 'test')      # Testbilder
IMG_SIZE  = (64, 64)                            # Einheitliche Bildgröße

# ── Daten laden ──────────────────────────────────────────────────────────────
def load_images_from_dir(directory):
    files = sorted(f for f in os.listdir(directory) if f.endswith('.jpg'))
    images, labels = [], []
    for fname in files:
        label_str = fname.rsplit('.', 1)[0].split('_')[1]
        label = 1 if label_str == 'True' else 0
        img = Image.open(os.path.join(directory, fname))
        images.append(img.copy())
        img.close()
        labels.append(label)
    return images, np.array(labels)

# ── Vorverarbeitung ───────────────────────────────────────────────────────────
def preprocess(images, size=IMG_SIZE):
    result = []
    for img in images:
        img_gray    = img.convert('L')          # Farbe entfernen → Graustufen
        img_resized = img_gray.resize(size)     # Auf 64x64 skalieren
        arr         = np.array(img_resized)     # PIL → NumPy Array
        arr_flat    = (arr / 255.0).flatten()   # Normalisieren + 2D → 1D
        result.append(arr_flat)
    return np.array(result)

# ── Daten vorbereiten ─────────────────────────────────────────────────────────
print("Lade und verarbeite Daten...")
train_images, y_train = load_images_from_dir(TRAIN_DIR)
test_images,  y_test  = load_images_from_dir(TEST_DIR)

X_train = preprocess(train_images)
X_test  = preprocess(test_images)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Klassen Training: {np.unique(y_train, return_counts=True)}\n")

# ── K-Fold Setup ──────────────────────────────────────────────────────────────
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# StratifiedKFold: stellt sicher dass in jedem Fold das Verhältnis 0/1 gleich bleibt
# shuffle=True: Daten vorher mischen
# random_state=42: Ergebnis ist reproduzierbar

# ── Baseline: Original-Parameter aus Modelle.py ───────────────────────────────
# Wir messen zuerst wie gut die manuell gewählten Parameter sind
# Am Ende vergleichen wir: Hat Optuna etwas Besseres gefunden?
print("=" * 55)
print("BASELINE (Original-Parameter aus Modelle.py)")
print("=" * 55)

dt_baseline = DecisionTreeClassifier(
    max_depth=10, min_samples_split=5, min_samples_leaf=1,
    class_weight='balanced', random_state=42
)
dt_baseline_cv  = cross_val_score(dt_baseline, X_train, y_train, cv=kfold, scoring='accuracy').mean()
dt_baseline.fit(X_train, y_train)
dt_baseline_acc = accuracy_score(y_test, dt_baseline.predict(X_test))

rf_baseline = RandomForestClassifier(
    n_estimators=100, max_depth=10, min_samples_split=5, min_samples_leaf=1,
    class_weight='balanced', oob_score=True, random_state=42
)
rf_baseline_cv  = cross_val_score(rf_baseline, X_train, y_train, cv=kfold, scoring='accuracy').mean()
rf_baseline.fit(X_train, y_train)
rf_baseline_acc = accuracy_score(y_test, rf_baseline.predict(X_test))

print(f"Decision Tree  → CV: {dt_baseline_cv:.3f} | Test: {dt_baseline_acc:.3f}")
print(f"Random Forest  → CV: {rf_baseline_cv:.3f} | Test: {rf_baseline_acc:.3f}\n")

# ── Optuna Storage (SQLite) ───────────────────────────────────────────────────
# Alle Versuche werden in dieser Datei gespeichert → für das Dashboard
STORAGE  = optuna.storages.RDBStorage(url="sqlite:///optuna_study.db")
N_TRIALS = 50   # Wie viele Parameterkombinationen pro Modell ausprobieren?

# ── Modell 1: Decision Tree Hyperparameter-Suche ─────────────────────────────
print("=" * 55)
print("DECISION TREE – Hyperparameter-Suche (QMC Sampler)")
print("=" * 55)

def dt_objective(trial):
    # trial.suggest_int: Optuna wählt einen Wert im angegebenen Bereich
    # Es merkt sich welche Werte gut waren und sucht dort weiter
    params = {
        "max_depth":         trial.suggest_int("max_depth", 2, 30),
        # Tiefe 2–30: zu tief → Baum lernt Trainingsdaten auswendig (Overfitting)
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        # Größere Werte → weniger Splits → einfacherer Baum
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        # Größere Werte → robusterer Baum, weniger Overfitting
    }
    model = DecisionTreeClassifier(
        **params, class_weight='balanced', random_state=42
        # **params entpackt das Dictionary zu einzelnen Parametern
    )
    scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    return scores.mean()   # Optuna maximiert diesen Wert

dt_study = optuna.create_study(
    study_name="decision_tree",
    direction="maximize",          # Wir wollen die Accuracy maximieren
    sampler=QMCSampler(seed=42),   # QMC: verteilt Versuche gleichmäßiger als reiner Zufall
    storage=STORAGE,               # Ergebnisse in SQLite speichern
    load_if_exists=True            # Falls Studie schon existiert: weitermachen
)
dt_study.optimize(dt_objective, n_trials=N_TRIALS, show_progress_bar=True)

dt_best_params = dt_study.best_params
dt_best_cv     = dt_study.best_value

# Finales Modell mit besten Parametern auf Testdaten prüfen
dt_best_model = DecisionTreeClassifier(
    **dt_best_params, class_weight='balanced', random_state=42
)
dt_best_model.fit(X_train, y_train)
dt_best_pred = dt_best_model.predict(X_test)
dt_best_acc  = accuracy_score(y_test, dt_best_pred)

print(f"\nBeste Parameter: {dt_best_params}")
print(f"CV-Accuracy:     {dt_best_cv:.3f}")
print(f"Test-Accuracy:   {dt_best_acc:.3f}")
print("\nDetaillierter Bericht:")
print(classification_report(y_test, dt_best_pred, target_names=['Kein Handschuh', 'Handschuh']))

# ── Modell 2: Random Forest Hyperparameter-Suche ──────────────────────────────
print("=" * 55)
print("RANDOM FOREST – Hyperparameter-Suche (QMC Sampler)")
print("=" * 55)

def rf_objective(trial):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 300, step=50),
        # Anzahl Bäume in 50er-Schritten: 50, 100, 150 ... 300
        # Mehr Bäume = stabiler, aber langsamer
        "max_depth":         trial.suggest_int("max_depth", 2, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
    }
    model = RandomForestClassifier(
        **params, class_weight='balanced', random_state=42, n_jobs=-1
        # n_jobs=-1: alle CPU-Kerne nutzen → schneller
    )
    scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    return scores.mean()

rf_study = optuna.create_study(
    study_name="random_forest",
    direction="maximize",
    sampler=QMCSampler(seed=42),
    storage=STORAGE,
    load_if_exists=True
)
rf_study.optimize(rf_objective, n_trials=N_TRIALS, show_progress_bar=True)

rf_best_params = rf_study.best_params
rf_best_cv     = rf_study.best_value

rf_best_model = RandomForestClassifier(
    **rf_best_params, class_weight='balanced', random_state=42, n_jobs=-1
)
rf_best_model.fit(X_train, y_train)
rf_best_pred = rf_best_model.predict(X_test)
rf_best_acc  = accuracy_score(y_test, rf_best_pred)

print(f"\nBeste Parameter: {rf_best_params}")
print(f"CV-Accuracy:     {rf_best_cv:.3f}")
print(f"Test-Accuracy:   {rf_best_acc:.3f}")
print("\nDetaillierter Bericht:")
print(classification_report(y_test, rf_best_pred, target_names=['Kein Handschuh', 'Handschuh']))

# ── Vergleich: Baseline vs. Optuna ────────────────────────────────────────────
print("=" * 55)
print("VERGLEICH: Baseline (manuell) vs. Optuna (automatisch)")
print("=" * 55)
print(f"{'Modell':<18} {'CV Baseline':>12} {'CV Optuna':>10} {'Test Baseline':>14} {'Test Optuna':>12}")
print("-" * 70)
print(f"{'Decision Tree':<18} {dt_baseline_cv:>12.3f} {dt_best_cv:>10.3f} {dt_baseline_acc:>14.3f} {dt_best_acc:>12.3f}")
print(f"{'Random Forest':<18} {rf_baseline_cv:>12.3f} {rf_best_cv:>10.3f} {rf_baseline_acc:>14.3f} {rf_best_acc:>12.3f}")
print("=" * 70)

print("\nDecision Tree  – Baseline: max_depth=10 | min_samples_split=5 | min_samples_leaf=1")
print(f"               – Optuna:   {dt_best_params}")
print(f"\nRandom Forest  – Baseline: n_estimators=100 | max_depth=10 | min_samples_split=5 | min_samples_leaf=1")
print(f"               – Optuna:   {rf_best_params}")

print("\n→ Bestes Gesamtmodell:", end=" ")
if dt_best_acc >= rf_best_acc:
    print(f"Decision Tree (optimiert) mit Test-Accuracy: {dt_best_acc:.3f}")
else:
    print(f"Random Forest (optimiert) mit Test-Accuracy: {rf_best_acc:.3f}")
