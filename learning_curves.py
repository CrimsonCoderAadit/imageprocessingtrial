import os, re, cv2, numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DATA_DIR     = "./coil-20-proc"
RANDOM_STATE = 42

# ── LOAD + PREPROCESS ──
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

# ── FEATURES ──
X_hog = np.array([hog(img, orientations=9, pixels_per_cell=(8,8),
                      cells_per_block=(2,2), visualize=False) for img in X_raw])

def extract_lbp(images):
    out = []
    for img in images:
        lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=64, range=(0,64), density=True)
        out.append(hist)
    return np.array(out)

X_lbp = extract_lbp(X_raw)

# ── SPLIT ──
X_hog_tr, _, y_tr, _ = train_test_split(
    X_hog, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
X_lbp_tr, _, y_lbp_tr, _ = train_test_split(
    X_lbp, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# ── NUMPY PCA ──
class NumpyPCA:
    def __init__(self, n): self.n = n
    def fit_transform(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n]
        return Xc @ self.components_.T
    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

# ── PREPARE REDUCED FEATURES ──
def prepare(X_tr, reducer, supervised=False, y_tr=None):
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_tr)
    if supervised:
        return reducer.fit_transform(X_s, y_tr)
    return reducer.fit_transform(X_s)

print("Preparing features...")
X_hog_pca = prepare(X_hog_tr, NumpyPCA(50))
X_hog_lda = prepare(X_hog_tr, LinearDiscriminantAnalysis(), supervised=True, y_tr=y_tr)
X_lbp_pca = prepare(X_lbp_tr, NumpyPCA(30))
X_lbp_lda = prepare(X_lbp_tr, LinearDiscriminantAnalysis(), supervised=True, y_tr=y_lbp_tr)

# ── PLOT LEARNING CURVES ──
print("Computing learning curves (this takes a few minutes)...")

configs = [
    ("HOG + PCA + SVM", X_hog_pca, y_tr,      SVC(C=10,  kernel='rbf')),
    ("HOG + LDA + SVM", X_hog_lda, y_tr,      SVC(C=0.1, kernel='linear')),
    ("LBP + PCA + SVM", X_lbp_pca, y_lbp_tr,  SVC(C=10,  kernel='rbf')),
    ("LBP + LDA + SVM", X_lbp_lda, y_lbp_tr,  SVC(C=10,  kernel='rbf')),
]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
train_sizes = np.linspace(0.1, 1.0, 8)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for ax, (name, X_r, y_r, clf) in zip(axes.flatten(), configs):
    print(f"  Computing: {name}")
    sizes, train_scores, val_scores = learning_curve(
        clf, X_r, y_r,
        train_sizes=train_sizes,
        cv=cv, scoring='accuracy', n_jobs=1)

    tr_mean = train_scores.mean(axis=1)
    tr_std  = train_scores.std(axis=1)
    va_mean = val_scores.mean(axis=1)
    va_std  = val_scores.std(axis=1)

    ax.plot(sizes, tr_mean, 'o-', color='steelblue',  label='Training Accuracy')
    ax.plot(sizes, va_mean, 's-', color='darkorange',  label='CV Accuracy')
    ax.fill_between(sizes, tr_mean-tr_std, tr_mean+tr_std, alpha=0.15, color='steelblue')
    ax.fill_between(sizes, va_mean-va_std, va_mean+va_std, alpha=0.15, color='darkorange')
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xlabel("Number of Training Samples")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.4, 1.05)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle("Learning Curves - COIL-20 Classical Pipelines",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150, bbox_inches='tight')
print("Saved: learning_curves.png")
