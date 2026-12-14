import os
import numpy as np
from PIL import Image
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

# ── Pfade ─────────────────────────────────────────────────────────────────────


DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

IMG_SIZE = (64, 64)  # Einheitliche Bildgröße

# ── Daten laden ─────────────────────────────────── ENES ──────────────────────


def load_images_from_dir(directory):
    files = sorted(f for f in os.listdir(directory) if f.endswith(".jpg"))
    images, labels = [], []
    for fname in files:

        label_str = fname.rsplit(".", 1)[0].split("_")[1]
        if label_str == "True":
            label = 1
        else:
            label = 0

        img = Image.open(os.path.join(directory, fname))
        images.append(img.copy())
        img.close()
        labels.append(label)
    return images, np.array(labels)


# ── Vorverarbeitung ──────────────────────────────── TOBI ─────────────────────


def preprocess(images, size=IMG_SIZE):
    result = []
    for img in images:
        img_gray = img.convert("L")  # Farbe entfernen → Graustufen
        img_resized = img_gray.resize(size)  # Auf 64x64 skalieren
        arr = np.array(img_resized)  # PIL → NumPy Array
        arr_norm = arr / 255.0  # Normalisieren auf [0, 1]
        arr_flat = arr_norm.flatten()  # 2D → 1D Vektor (4096 Werte)
        result.append(arr_flat)
    return np.array(result)


# ── Daten vorbereiten ────────────────────────────── TOBI ─────────────────────


print("Lade und verarbeite Daten...")
train_images, y_train = load_images_from_dir(TRAIN_DIR)
test_images, y_test = load_images_from_dir(TEST_DIR)

X_train = preprocess(train_images)  # Feature-Matrix Training
X_test = preprocess(test_images)  # Feature-Matrix Test

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Klassen Training: {np.unique(y_train, return_counts=True)}\n")

# ── K-Fold Cross-Validation Setup ────────────────── ENES ────────────────────


kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# StratifiedKFold stellt sicher, dass in jedem Fold das Verhältnis 0/1 gleich bleibt
# shuffle=True mischt die Daten vor dem Aufteilen
# random_state=42 macht das Ergebnis reproduzierbar

# ── Modell 1: Decision Tree ──────────────────────── ENES ────────────────────


print("=" * 50)
print("DECISION TREE")
print("=" * 50)

dt_model = DecisionTreeClassifier(
    max_depth=10,  # Maximale Tiefe des Baums (verhindert Overfitting)
    min_samples_split=5,  # Mindestanzahl Samples um einen Knoten zu splitten
    class_weight="balanced",  # Gleicht unbalancierte Klassen aus (92 vs 40)
    random_state=42,
)

dt_scores = cross_val_score(dt_model, X_train, y_train, cv=kfold, scoring="accuracy")
# cross_val_score trainiert und testet das Modell in jedem der 5 Folds

print(f"CV Accuracy pro Fold: {dt_scores.round(3)}")
print(f"Durchschnitt:         {dt_scores.mean():.3f}")
print(f"Standardabweichung:   {dt_scores.std():.3f}")

# Finales Training auf allen Trainingsdaten und Test auf Testdaten
dt_model.fit(X_train, y_train)  # Modell auf allen Trainingsdaten trainieren
dt_pred = dt_model.predict(X_test)  # Vorhersagen auf Testdaten
dt_acc = accuracy_score(y_test, dt_pred)  # Genauigkeit berechnen

print(f"\nTestdaten Accuracy: {dt_acc:.3f}")
print("\nDetaillierter Bericht:")
print(
    classification_report(y_test, dt_pred, target_names=["Kein Handschuh", "Handschuh"])
)

# ── Modell 2: Random Forest ──────────────────────── TOBI ────────────────────


print("=" * 50)
print("RANDOM FOREST")
print("=" * 50)

rf_model = RandomForestClassifier(
    n_estimators=100,  # Anzahl der Bäume im Wald
    max_depth=10,  # Maximale Tiefe jedes Baums
    min_samples_split=5,  # Mindestanzahl Samples um einen Knoten zu splitten
    class_weight="balanced",  # Gleicht unbalancierte Klassen aus (92 vs 40)
    oob_score=True,  # Out-of-Bag Score: kostenlose extra Validierung
    random_state=42,
)

rf_scores = cross_val_score(rf_model, X_train, y_train, cv=kfold, scoring="accuracy")

print(f"CV Accuracy pro Fold: {rf_scores.round(3)}")
print(f"Durchschnitt:         {rf_scores.mean():.3f}")
print(f"Standardabweichung:   {rf_scores.std():.3f}")

# Finales Training und Test ───────────────────────── TOBI ────────────────────


rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print(f"\nTestdaten Accuracy:  {rf_acc:.3f}")
print(
    f"Out-of-Bag Score:    {rf_model.oob_score_:.3f}"
)  # Bonus-Metrik aus dem Training
print("\nDetaillierter Bericht:")
print(
    classification_report(y_test, rf_pred, target_names=["Kein Handschuh", "Handschuh"])
)

# ── Vergleich ────────────────────────────── ENES & TOBI (zusammen) ──────────


print("=" * 50)
print("VERGLEICH")
print("=" * 50)

print(f"Decision Tree  → CV: {dt_scores.mean():.3f} | Test: {dt_acc:.3f}")
print(f"Random Forest  → CV: {rf_scores.mean():.3f} | Test: {rf_acc:.3f}")

if rf_acc > dt_acc:
    print("\nBestes Modell: Random Forest")
else:
    print("\nBestes Modell: Decision Tree")
