import os, re, cv2, numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

DATA_DIR     = "./coil-20-proc"
RANDOM_STATE = 42
CLASS_NAMES  = [f"obj{i+1}" for i in range(20)]

# ── STEP 1: PREPROCESSING ──
print("="*55)
print("STEP 1: Preprocessing")
print("="*55)
X_raw, y = [], []
pattern = re.compile(r"obj(\d+)__\d+\.png", re.IGNORECASE)
for fname in sorted(os.listdir(DATA_DIR)):
    m = pattern.match(fname)
    if m:
        img = cv2.imread(os.path.join(DATA_DIR, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (128, 128))
        img = cv2.GaussianBlur(img, (3,3), 0)
        img = img.astype(np.float64) / 255.0
        X_raw.append(img)
        y.append(int(m.group(1)) - 1)
X_raw = np.array(X_raw)
y     = np.array(y)
print(f"Total images : {len(X_raw)} | Classes: {len(set(y))} | Shape: {X_raw[0].shape}")

# ── STEP 2: FEATURE EXTRACTION ──
print("\n" + "="*55)
print("STEP 2: Feature Extraction")
print("="*55)
def extract_hog(images):
    return np.array([hog(img, orientations=9, pixels_per_cell=(8,8),
                         cells_per_block=(2,2), visualize=False) for img in images])

def extract_lbp(images, P=8, R=1, n_bins=64):
    out = []
    for img in images:
        lbp  = local_binary_pattern(img, P=P, R=R, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0,n_bins), density=True)
        out.append(hist)
    return np.array(out)

X_hog = extract_hog(X_raw)
X_lbp = extract_lbp(X_raw)
print(f"HOG feature length : {X_hog.shape[1]}")
print(f"LBP feature length : {X_lbp.shape[1]}")

# ── STEP 3: TRAIN/TEST SPLIT ──
print("\n" + "="*55)
print("STEP 3: Train/Test Split (80/20 stratified)")
print("="*55)
X_hog_tr, X_hog_te, y_tr, y_te = train_test_split(
    X_hog, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
X_lbp_tr, X_lbp_te, _,   _    = train_test_split(
    X_lbp, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(y_tr)} | Test: {len(y_te)}")

# ── NUMPY PCA (avoids sklearn bug) ──
class NumpyPCA:
    def __init__(self, n_components):
        self.n = n_components
    def fit_transform(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n]
        return Xc @ self.components_.T
    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

# ── STEP 4 & 5: TRAINING + EVALUATION ──
print("\n" + "="*55)
print("STEP 4 & 5: Model Training and Evaluation")
print("="*55)

svm_params = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}

def run(X_tr, X_te, y_tr, y_te, reducer, name, supervised=False):
    print(f"\n--- {name} ---")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # LDA needs y labels, PCA does not
    if supervised:
        X_tr_r = reducer.fit_transform(X_tr_s, y_tr)
    else:
        X_tr_r = reducer.fit_transform(X_tr_s)
    X_te_r = reducer.transform(X_te_s)

    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(SVC(), svm_params, cv=cv, scoring='accuracy', n_jobs=1)
    grid.fit(X_tr_r, y_tr)
    y_pred   = grid.predict(X_te_r)
    test_acc = accuracy_score(y_te, y_pred)
    print(f"  Best Params  : {grid.best_params_}")
    print(f"  CV Accuracy  : {grid.best_score_:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(classification_report(y_te, y_pred, target_names=CLASS_NAMES))
    return test_acc, grid.best_score_, y_pred

r1 = run(X_hog_tr, X_hog_te, y_tr, y_te, NumpyPCA(50),                "HOG + PCA + SVM", supervised=False)
r2 = run(X_hog_tr, X_hog_te, y_tr, y_te, LinearDiscriminantAnalysis(),"HOG + LDA + SVM", supervised=True)
r3 = run(X_lbp_tr, X_lbp_te, y_tr, y_te, NumpyPCA(30),                "LBP + PCA + SVM", supervised=False)
r4 = run(X_lbp_tr, X_lbp_te, y_tr, y_te, LinearDiscriminantAnalysis(),"LBP + LDA + SVM", supervised=True)

# ── CONFUSION MATRICES ──
print("\nGenerating confusion matrices...")
fig, axes = plt.subplots(2, 2, figsize=(18, 16))
for ax, (name, res) in zip(axes.flatten(), [
    ("HOG + PCA + SVM", r1), ("HOG + LDA + SVM", r2),
    ("LBP + PCA + SVM", r3), ("LBP + LDA + SVM", r4)]):
    cm = confusion_matrix(y_te, res[2])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, cbar=False)
    ax.set_title(f"{name}\nTest Acc: {res[0]:.4f}", fontsize=11, fontweight='bold')
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.tick_params(axis='x', rotation=45)
plt.suptitle("Confusion Matrices - COIL-20", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches='tight')
print("Saved: confusion_matrices.png")

# ── FINAL SUMMARY ──
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"{'Method':<25} {'CV Acc':>10} {'Test Acc':>10}")
print("-"*60)
for name, r in [("HOG + PCA + SVM",r1),("HOG + LDA + SVM",r2),
                ("LBP + PCA + SVM",r3),("LBP + LDA + SVM",r4)]:
    print(f"{name:<25} {r[1]:>10.4f} {r[0]:>10.4f}")
print(f"{'MobileNetV2':<25} {'N/A':>10} {'0.9931':>10}")
print("="*60)
