"""
Évalue le modèle entraîné et génère un rapport visuel (eval_report.png).
Usage : python3 eval.py
"""
from pathlib import Path
import random, torch, torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision.models import mobilenet_v2
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import confusion_matrix

# ── Config ────────────────────────────────────────────────────
MODEL_PATH = Path('gesture_model.pth')
DATA_DIR   = Path('training_data')
TEST_RATIO = 0.2          # 20 % des images réservées pour l'éval
SEED       = 42
OUT_FILE   = 'eval_report.png'

if torch.cuda.is_available():      device = torch.device('cuda')
elif torch.backends.mps.is_available(): device = torch.device('mps')
else:                              device = torch.device('cpu')

# ── Transforms ────────────────────────────────────────────────
T = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ── Dataset ───────────────────────────────────────────────────
class GestureDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        return T(Image.open(path).convert('RGB')), label

# ── Load model ────────────────────────────────────────────────
print(f'Device : {device}')
print('Chargement du modèle…')
ckpt        = torch.load(MODEL_PATH, map_location=device, weights_only=False)
class_names = ckpt['classes']
n           = len(class_names)

m = mobilenet_v2(weights=None)
m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, n))
m.load_state_dict(ckpt['state_dict'])
m = m.to(device).eval()
print(f'Classes : {class_names}\n')

# ── Split train / test ────────────────────────────────────────
random.seed(SEED)
train_samples, test_samples = [], []
per_class_counts = {}

for idx, cls in enumerate(class_names):
    paths = sorted((DATA_DIR / cls).glob('*.jpg'))
    random.shuffle(paths)
    cut   = max(1, int(len(paths) * TEST_RATIO))
    test_samples  += [(str(p), idx) for p in paths[:cut]]
    train_samples += [(str(p), idx) for p in paths[cut:]]
    per_class_counts[cls] = {'total': len(paths), 'test': cut, 'train': len(paths)-cut}

print(f'Train : {len(train_samples)} images  |  Test : {len(test_samples)} images')

# ── Inference ─────────────────────────────────────────────────
def run_inference(samples):
    ds     = GestureDataset(samples)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            probs = torch.softmax(m(imgs), dim=1).cpu()
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

print('Évaluation sur le jeu de test…')
y_true, y_pred, y_probs = run_inference(test_samples)
print('Évaluation sur le jeu d\'entraînement…')
y_true_tr, y_pred_tr, _ = run_inference(train_samples)

acc_test  = (y_true  == y_pred).mean()   * 100
acc_train = (y_true_tr == y_pred_tr).mean() * 100
print(f'\nAccuracy train : {acc_train:.1f}%')
print(f'Accuracy test  : {acc_test:.1f}%')

# Per-class accuracy
per_class_acc = []
for i in range(n):
    mask = y_true == i
    acc  = (y_pred[mask] == i).mean() * 100 if mask.sum() > 0 else 0
    per_class_acc.append(acc)

# ── Plot ──────────────────────────────────────────────────────
DARK   = '#0D0D18'
SURF   = '#16162A'
SURF2  = '#1E1E35'
TEAL   = '#00E4C8'
ORANGE = '#FF5A1F'
TEXT   = '#E8EAF5'
MUTED  = '#6B7090'
GREEN  = '#5EF0A0'
RED    = '#FF4060'

PALETTE = [TEAL, ORANGE, '#FFB830', GREEN, '#C084FC', RED, '#60A5FA', '#F472B6']

plt.rcParams.update({
    'figure.facecolor': DARK, 'axes.facecolor': SURF,
    'text.color': TEXT, 'axes.labelcolor': TEXT,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.edgecolor': SURF2, 'grid.color': SURF2,
    'font.family': 'monospace', 'font.size': 11,
})

fig = plt.figure(figsize=(16, 10), facecolor=DARK)
fig.suptitle('Rapport d\'évaluation — Modèle PyTorch Gestes',
             fontsize=16, fontweight='bold', color=TEXT, y=0.97)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38,
                       left=0.06, right=0.97, top=0.91, bottom=0.08)

# ── 1. Accuracy globale (gauge) ───────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(SURF)
ax1.set_aspect('equal')
ax1.set_title('Accuracy globale', color=TEXT, fontweight='bold', pad=10)

for val, col, label, r in [
    (acc_train, ORANGE, f'Train\n{acc_train:.1f}%', 0.75),
    (acc_test,  TEAL,   f'Test\n{acc_test:.1f}%',   0.52),
]:
    theta = np.linspace(0, 2*np.pi, 300)
    ax1.plot(r*np.cos(theta), r*np.sin(theta), color=SURF2, lw=8, solid_capstyle='round')
    end = 2*np.pi * val/100
    t   = np.linspace(np.pi/2, np.pi/2 - end, 300)
    ax1.plot(r*np.cos(t), r*np.sin(t), color=col, lw=8, solid_capstyle='round')
    ax1.text(0, r, label, ha='center', va='center', color=col,
             fontsize=9, fontweight='bold')

ax1.set_xlim(-1.1, 1.1); ax1.set_ylim(-1.1, 1.1)
ax1.axis('off')

# ── 2. Accuracy par classe ────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(SURF)
ax2.set_title('Accuracy par classe (test)', color=TEXT, fontweight='bold', pad=10)

short = class_names
colors = [GREEN if a >= 80 else ORANGE if a >= 60 else RED for a in per_class_acc]
bars = ax2.barh(short, per_class_acc, color=colors, height=0.55, zorder=2)
ax2.set_xlim(0, 110)
ax2.axvline(100, color=SURF2, lw=1, ls='--')
ax2.grid(axis='x', color=SURF2, zorder=1)
ax2.set_xlabel('Accuracy (%)', color=MUTED)
for bar, val in zip(bars, per_class_acc):
    ax2.text(val + 1.5, bar.get_y() + bar.get_height()/2,
             f'{val:.0f}%', va='center', color=TEXT, fontsize=9, fontweight='bold')

# ── 3. Distribution des samples ───────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(SURF)
ax3.set_title('Images par classe', color=TEXT, fontweight='bold', pad=10)

totals = [per_class_counts[c]['total'] for c in class_names]
trains = [per_class_counts[c]['train'] for c in class_names]
tests  = [per_class_counts[c]['test']  for c in class_names]
x = np.arange(n)
w = 0.35
ax3.bar(x - w/2, trains, w, label='Train', color=TEAL,   alpha=0.85, zorder=2)
ax3.bar(x + w/2, tests,  w, label='Test',  color=ORANGE, alpha=0.85, zorder=2)
ax3.set_xticks(x); ax3.set_xticklabels(short, fontsize=9)
ax3.grid(axis='y', color=SURF2, zorder=1)
ax3.set_ylabel('Nombre d\'images', color=MUTED)
ax3.legend(facecolor=SURF2, edgecolor=SURF2, labelcolor=TEXT, fontsize=9)
for xi, (tr, te) in enumerate(zip(trains, tests)):
    ax3.text(xi - w/2, tr + 0.5, str(tr), ha='center', fontsize=8, color=TEAL)
    ax3.text(xi + w/2, te + 0.5, str(te), ha='center', fontsize=8, color=ORANGE)

# ── 4. Matrice de confusion ───────────────────────────────────
ax4 = fig.add_subplot(gs[1, :2])
ax4.set_facecolor(SURF)
ax4.set_title('Matrice de confusion (test)', color=TEXT, fontweight='bold', pad=10)

cm     = confusion_matrix(y_true, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

im = ax4.imshow(cm_pct, cmap='YlGn', vmin=0, vmax=100, aspect='auto')
cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
cbar.ax.yaxis.set_tick_params(color=MUTED)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED)
cbar.set_label('%', color=MUTED)

ax4.set_xticks(range(n)); ax4.set_xticklabels(short, fontsize=9)
ax4.set_yticks(range(n)); ax4.set_yticklabels(short, fontsize=9)
ax4.set_xlabel('Prédit', color=MUTED)
ax4.set_ylabel('Réel', color=MUTED)

for i in range(n):
    for j in range(n):
        raw = cm[i, j]
        pct = cm_pct[i, j]
        col = DARK if pct > 50 else TEXT
        ax4.text(j, i, f'{pct:.0f}%\n({raw})',
                 ha='center', va='center', fontsize=9,
                 fontweight='bold' if i==j else 'normal', color=col)

# ── 5. Confidence moyenne par classe ──────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(SURF)
ax5.set_title('Confiance moyenne\n(top-1, test)', color=TEXT, fontweight='bold', pad=10)

mean_conf = []
for i in range(n):
    mask = y_true == i
    if mask.sum() > 0:
        mean_conf.append(y_probs[mask, i].mean() * 100)
    else:
        mean_conf.append(0)

colors2 = [PALETTE[i % len(PALETTE)] for i in range(n)]
wedges, texts, autotexts = ax5.pie(
    mean_conf, labels=short, colors=colors2,
    autopct='%1.1f%%', startangle=90,
    wedgeprops={'edgecolor': DARK, 'linewidth': 2},
    textprops={'color': TEXT, 'fontsize': 9},
)
for at in autotexts:
    at.set_color(DARK); at.set_fontweight('bold'); at.set_fontsize(8)

# ── Save ──────────────────────────────────────────────────────
plt.savefig(OUT_FILE, dpi=150, bbox_inches='tight', facecolor=DARK)
print(f'\n✅ Rapport sauvegardé → {OUT_FILE}')

# Print summary table
print('\n── Résumé ──────────────────────────────')
print(f'{"Classe":<20} {"Images":>7} {"Test":>6} {"Acc":>7}')
print('─' * 44)
for i, cls in enumerate(class_names):
    print(f'{cls:<20} {per_class_counts[cls]["total"]:>7} {per_class_counts[cls]["test"]:>6} {per_class_acc[i]:>6.1f}%')
print('─' * 44)
print(f'{"TOTAL / GLOBAL":<20} {sum(totals):>7} {sum(tests):>6} {acc_test:>6.1f}%')
print(f'{"(train)":<20} {"":>7} {"":>6} {acc_train:>6.1f}%')
