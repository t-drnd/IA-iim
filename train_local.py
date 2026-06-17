"""
Collecte de données + entraînement PyTorch via webcam (standalone, sans navigateur).

Usage:
  python3 train_local.py

Contrôles fenêtre webcam:
  Maintenir 1/2/3/4  → enregistrer des frames pour la classe correspondante
  T                  → lancer l'entraînement
  Q                  → quitter
"""
import os, sys, time, shutil
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image

# ── Config ────────────────────────────────────────────────────
CLASSES = [
    {'key': '1', 'name': 'poing ferme',      'color': (0, 220, 180)},
    {'key': '2', 'name': 'main ouverte',     'color': (80, 200, 255)},
    {'key': '3', 'name': 'signe V',          'color': (255, 180, 60)},
    {'key': '4', 'name': 'pouce en l air',   'color': (255, 120, 200)},
    {'key': '5', 'name': 'rien',             'color': (120, 120, 200)},
]
EPOCHS    = 15
DATA_DIR  = Path('training_data')
MODEL_OUT = Path('gesture_model.pth')
TARGET_PER_CLASS = 80  # images visées par classe

# ── Device ────────────────────────────────────────────────────
if torch.cuda.is_available():      device = torch.device('cuda')
elif torch.backends.mps.is_available(): device = torch.device('mps')
else:                              device = torch.device('cpu')

print(f'Device: {device}')

# ── Transforms ────────────────────────────────────────────────
T_TRAIN = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
    transforms.RandomRotation(20),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ── Dataset ───────────────────────────────────────────────────
class GestureDataset(Dataset):
    def __init__(self, root, classes, transform=None):
        self.transform = transform
        self.samples   = []
        for idx, cls in enumerate(classes):
            d = root / cls
            if d.exists():
                for p in d.glob('*.jpg'):
                    self.samples.append((str(p), idx))

    def __len__(self):  return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, label

# ── Model ─────────────────────────────────────────────────────
def build_model(n):
    m = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for p in m.features.parameters():
        p.requires_grad = False
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, n))
    return m.to(device)

# ── Training ──────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward(); optimizer.step()
        loss_sum += loss.item()
        correct  += (out.argmax(1) == labels).sum().item()
        total    += labels.size(0)
    return loss_sum / len(loader), 100 * correct / total if total else 0

def train():
    class_names = [c['name'] for c in CLASSES]
    print('\n━━━ ENTRAÎNEMENT AMÉLIORÉ ━━━')
    ds = GestureDataset(DATA_DIR, class_names, T_TRAIN)
    if len(ds) == 0:
        print('❌ Aucune image trouvée !'); return False

    counts = {c: len(list((DATA_DIR/c).glob('*.jpg'))) for c in class_names if (DATA_DIR/c).exists()}
    print(f'Images : {counts}  |  Total : {len(ds)}')

    loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=True, num_workers=0)
    model  = build_model(len(class_names))

    # Loss pondérée — compense les déséquilibres entre classes
    cnt_list = [counts.get(c, 1) for c in class_names]
    max_cnt  = max(cnt_list)
    weights  = torch.tensor([max_cnt / c for c in cnt_list], dtype=torch.float).to(device)
    print(f'Poids de loss : {[f"{w:.2f}" for w in weights.tolist()]}')
    crit = nn.CrossEntropyLoss(weight=weights)

    ep1 = max(1, EPOCHS // 3)
    ep2 = EPOCHS - ep1

    # ── Phase 1 : tête seule ──────────────────────────────────
    print(f'\n🔒 Phase 1 — tête seule ({ep1} époques)')
    opt1  = optim.Adam(model.classifier.parameters(), lr=1e-3)
    sch1  = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep1)
    for ep in range(1, ep1 + 1):
        loss, acc = run_epoch(model, loader, opt1, crit)
        sch1.step()
        bar = '█' * int(ep / EPOCHS * 20) + '░' * (20 - int(ep / EPOCHS * 20))
        print(f'  [{bar}] {ep:2d}/{EPOCHS}  perte {loss:.3f}  acc {acc:.1f}%')

    # ── Phase 2 : dégel des 5 derniers blocs du backbone ──────
    print(f'\n🔓 Phase 2 — fine-tune couches 14-18 ({ep2} époques)')
    for p in model.features[14:].parameters():
        p.requires_grad = True
    opt2 = optim.Adam([
        {'params': model.features[14:].parameters(), 'lr': 5e-5},
        {'params': model.classifier.parameters(),    'lr': 2e-4},
    ])
    sch2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2)
    for ep in range(ep1 + 1, EPOCHS + 1):
        loss, acc = run_epoch(model, loader, opt2, crit)
        sch2.step()
        bar = '█' * int(ep / EPOCHS * 20) + '░' * (20 - int(ep / EPOCHS * 20))
        print(f'  [{bar}] {ep:2d}/{EPOCHS}  perte {loss:.3f}  acc {acc:.1f}%')

    torch.save({'classes': class_names, 'state_dict': model.state_dict()}, MODEL_OUT)
    print(f'\n✅ Modèle sauvegardé → {MODEL_OUT}')
    print('   Lance python3 app.py et joue dans le navigateur !\n')
    return True

# ── UI helpers ────────────────────────────────────────────────
FONT      = cv2.FONT_HERSHEY_SIMPLEX
BG_COLOR  = (18, 18, 28)

def draw_ui(frame, counts, recording_key, fps_str):
    h, w = frame.shape[:2]

    # Right panel background
    panel_w = 260
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (12, 12, 20), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Title
    cv2.putText(frame, 'IA REFLEXE TRAINER', (w - panel_w + 10, 28),
                FONT, 0.5, (0, 228, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f'device: {str(device).upper()}  {fps_str}',
                (w - panel_w + 10, 46), FONT, 0.38, (80, 80, 120), 1, cv2.LINE_AA)

    # Separator
    cv2.line(frame, (w - panel_w, 54), (w, 54), (30, 30, 50), 1)

    # Class list
    y = 78
    for cls in CLASSES:
        is_rec = (recording_key == cls['key'])
        col    = cls['color'] if is_rec else (60, 60, 90)
        n      = counts.get(cls['name'], 0)
        needed = max(0, TARGET_PER_CLASS - n)

        label = f"[{cls['key']}] {cls['name']}"
        cv2.putText(frame, label, (w - panel_w + 10, y), FONT, 0.44, col, 1, cv2.LINE_AA)

        bar_x  = w - panel_w + 10
        bar_y  = y + 6
        bar_w  = int(panel_w - 20)
        bar_h  = 6
        filled = int(min(n / TARGET_PER_CLASS, 1.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (30, 30, 50), -1)
        if filled > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), col, -1)

        status = f'{n} imgs' + (f'  ({needed} restantes)' if needed > 0 else '  ✓')
        cv2.putText(frame, status, (w - panel_w + 10, y + 22), FONT, 0.36,
                    (0, 200, 160) if n >= TARGET_PER_CLASS else (100, 100, 140), 1, cv2.LINE_AA)

        if is_rec:
            cv2.putText(frame, '● REC', (w - 60, y), FONT, 0.44, (60, 80, 255), 1, cv2.LINE_AA)

        y += 52

    # Bottom hint
    total = sum(counts.values())
    cv2.line(frame, (w - panel_w, y), (w, y), (30, 30, 50), 1)
    y += 20
    cv2.putText(frame, f'Total : {total} images', (w - panel_w + 10, y),
                FONT, 0.42, (80, 80, 120), 1, cv2.LINE_AA)
    y += 22
    cv2.putText(frame, 'Maintenir 1/2/3/4 = enregistrer', (w - panel_w + 10, y),
                FONT, 0.38, (60, 60, 100), 1, cv2.LINE_AA)
    y += 18
    cv2.putText(frame, 'T = entrainer   Q = quitter', (w - panel_w + 10, y),
                FONT, 0.38, (60, 60, 100), 1, cv2.LINE_AA)

    # Recording overlay on camera
    if recording_key:
        cls = next(c for c in CLASSES if c['key'] == recording_key)
        cv2.rectangle(frame, (0, 0), (w - panel_w, h), cls['color'], 4)
        cv2.putText(frame, f'ENREGISTREMENT : {cls["name"].upper()}',
                    (12, h - 18), FONT, 0.6, cls['color'], 2, cv2.LINE_AA)

    return frame

# ── Main ──────────────────────────────────────────────────────
def main():
    # Clean stale data? ask user
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        print(f'\nDossier training_data/ existant détecté.')
        ans = input('Effacer les données existantes et repartir de zéro ? [o/N] ').strip().lower()
        if ans == 'o':
            shutil.rmtree(DATA_DIR)
            print('Données effacées.\n')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('❌ Impossible d\'ouvrir la webcam.'); sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print('\n━━━ COLLECTE DE DONNÉES ━━━')
    print('Maintiens une touche (1/2/3/4) pour enregistrer.')
    print(f'Objectif : {TARGET_PER_CLASS} images par classe.')
    print('Appuie sur T pour entraîner, Q pour quitter.\n')

    class_names  = [c['name'] for c in CLASSES]
    key_to_cls   = {c['key']: c['name'] for c in CLASSES}
    recording_key = None
    frame_counts = {}  # will be refreshed each frame
    last_time    = time.time()
    fps_str      = ''

    for cls in class_names:
        (DATA_DIR / cls).mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)  # mirror

        # FPS
        now      = time.time()
        fps_str  = f'{1/(now - last_time):.0f} fps' if (now - last_time) > 0 else ''
        last_time = now

        # Count existing samples
        for c in class_names:
            d = DATA_DIR / c
            frame_counts[c] = len(list(d.glob('*.jpg'))) if d.exists() else 0

        # Save frame if recording
        if recording_key and recording_key in key_to_cls:
            cls_name = key_to_cls[recording_key]
            cls_dir  = DATA_DIR / cls_name
            idx      = frame_counts.get(cls_name, 0)
            # Resize to 224×224 for storage efficiency
            small = cv2.resize(frame, (224, 224))
            cv2.imwrite(str(cls_dir / f'frame_{idx:05d}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 90])

        draw_ui(frame, frame_counts, recording_key, fps_str)
        cv2.imshow('IA·Reflexe — Trainer', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break

        elif key == ord('t') or key == ord('T'):
            cap.release()
            cv2.destroyAllWindows()
            train()
            return

        # Key held detection: check if key matches 1–4
        elif key in [ord(k) for k in key_to_cls]:
            recording_key = chr(key)
        elif key == 255 or key == -1:
            # No key pressed — only stop recording if we were recording
            pass
        else:
            recording_key = None

    cap.release()
    cv2.destroyAllWindows()

# waitKey returns 255 on Mac when no key is held — handle hold logic with a different approach
# We'll use a simpler: set recording on keydown, clear on any OTHER key press

def main_v2():
    """Version avec gestion correcte du 'maintien' de touche sur macOS."""
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        print(f'\nDossier training_data/ existant détecté.')
        ans = input('Effacer les données existantes et repartir de zéro ? [o/N] ').strip().lower()
        if ans == 'o':
            shutil.rmtree(DATA_DIR)
            print('Données effacées.\n')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('❌ Impossible d\'ouvrir la webcam.'); sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print('\n━━━ COLLECTE DE DONNÉES ━━━')
    print('Appuie sur 1/2/3/4 pour BASCULER entre les classes (toggle).')
    print(f'Objectif : {TARGET_PER_CLASS} images par classe.')
    print('Appuie de nouveau sur la même touche pour ARRÊTER l\'enregistrement.')
    print('Appuie sur T pour entraîner, Q pour quitter.\n')

    class_names   = [c['name'] for c in CLASSES]
    key_to_cls    = {ord(c['key']): c['name'] for c in CLASSES}
    recording_key = None
    frame_counts  = {}
    last_time     = time.time()
    fps_str       = ''
    last_key      = None

    for cls in class_names:
        (DATA_DIR / cls).mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)

        now       = time.time()
        fps_str   = f'{1/(now - last_time + 1e-9):.0f} fps'
        last_time = now

        for c in class_names:
            d = DATA_DIR / c
            frame_counts[c] = len(list(d.glob('*.jpg'))) if d.exists() else 0

        if recording_key and recording_key in key_to_cls.values():
            cls_dir = DATA_DIR / recording_key
            idx     = frame_counts.get(recording_key, 0)
            small   = cv2.resize(frame, (224, 224))
            cv2.imwrite(str(cls_dir / f'frame_{idx:05d}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Map recording_key (str name) back to key char for UI
        rec_key_char = None
        if recording_key:
            for k, v in {c['key']: c['name'] for c in CLASSES}.items():
                if v == recording_key: rec_key_char = k; break

        draw_ui(frame, frame_counts, rec_key_char, fps_str)
        cv2.imshow('IA·Reflexe — Trainer', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 255:
            pass  # no key event
        elif key == ord('q') or key == 27:
            break
        elif key in (ord('t'), ord('T')):
            cap.release()
            cv2.destroyAllWindows()
            train()
            return
        elif key in key_to_cls:
            cls_name = key_to_cls[key]
            if recording_key == cls_name:
                recording_key = None  # toggle off
                print(f'⏹  Arrêt enregistrement : {cls_name}')
            else:
                recording_key = cls_name
                print(f'⏺  Enregistrement : {cls_name}')
        else:
            recording_key = None

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main_v2()
