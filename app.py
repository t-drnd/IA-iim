import os, io, base64, threading, shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit

app = Flask(__name__)
app.config['SECRET_KEY'] = 'pytorch-reflexe'
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

DATA_DIR   = Path('training_data')
MODEL_PATH = Path('gesture_model.pth')

# ── Global state ──────────────────────────────────────────────
current_model = None
class_names   = []
is_training   = False
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

T_TRAIN = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
    transforms.RandomRotation(20),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
T_INFER = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Dataset ───────────────────────────────────────────────────
class GestureDataset(Dataset):
    def __init__(self, root: Path, classes: list, transform=None):
        self.samples = []
        self.transform = transform
        for idx, cls in enumerate(classes):
            cls_dir = root / cls
            if cls_dir.exists():
                for p in cls_dir.iterdir():
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                        self.samples.append((str(p), idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

# ── Model ─────────────────────────────────────────────────────
def build_model(num_classes: int):
    m = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for p in m.features.parameters():
        p.requires_grad = False
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(m.last_channel, num_classes),
    )
    return m.to(device)

# ── Training (background thread) ──────────────────────────────
def _run_epoch(model, loader, optimizer, criterion, device, ep, total_ep, prog_fn, phase_offset, total_batches):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for bi, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        correct  += (out.argmax(1) == labels).sum().item()
        total    += labels.size(0)
        p = (phase_offset + bi + 1) / total_batches
        prog_fn(p, ep, total_ep)
    return loss_sum / len(loader), 100 * correct / total if total else 0

def train_bg(classes: list, epochs: int, sid: str):
    global current_model, class_names, is_training
    is_training = True

    def log(msg):  socketio.emit('log', {'msg': msg}, to=sid)
    def prog(p, ep, total): socketio.emit('progress', {'p': p, 'ep': ep, 'total': total}, to=sid)

    try:
        log(f'📦 Chargement de {len(classes)} classe(s)…')
        ds = GestureDataset(DATA_DIR, classes, T_TRAIN)
        if len(ds) == 0:
            log('❌ Aucune image trouvée !'); return
        loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=True, num_workers=0)
        log(f'✅ {len(ds)} images — device: {str(device).upper()}')

        # Poids inversement proportionnels à la fréquence de chaque classe
        counts = [sum(1 for _, lbl in ds.samples if lbl == i) for i in range(len(classes))]
        w = torch.tensor([max(counts) / max(c, 1) for c in counts], dtype=torch.float).to(device)
        log(f'⚖️  Poids de loss : {[f"{x:.2f}" for x in w.tolist()]}')
        criterion = nn.CrossEntropyLoss(weight=w)

        model = build_model(len(classes))

        # ── Phase 1 : tête seule ──────────────────────────────
        ep1     = max(1, epochs // 3)
        ep2     = epochs - ep1
        total_b = epochs * len(loader)
        log(f'🔒 Phase 1 ({ep1} époques) — tête de classification…')
        opt1 = optim.Adam(model.classifier.parameters(), lr=1e-3)
        sch1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep1)
        for ep in range(1, ep1 + 1):
            offset = (ep - 1) * len(loader)
            loss, acc = _run_epoch(model, loader, opt1, criterion, device, ep, epochs, prog, offset, total_b)
            sch1.step()
            log(f'  [{ep}/{epochs}] perte {loss:.3f} acc {acc:.1f}%')

        # ── Phase 2 : dégel des 5 derniers blocs ─────────────
        log(f'🔓 Phase 2 ({ep2} époques) — fine-tune couches 14-18…')
        for p in model.features[14:].parameters():
            p.requires_grad = True
        opt2 = optim.Adam([
            {'params': model.features[14:].parameters(), 'lr': 5e-5},
            {'params': model.classifier.parameters(),    'lr': 2e-4},
        ])
        sch2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2)
        for ep in range(ep1 + 1, epochs + 1):
            offset = (ep - 1) * len(loader)
            loss, acc = _run_epoch(model, loader, opt2, criterion, device, ep, epochs, prog, offset, total_b)
            sch2.step()
            log(f'  [{ep}/{epochs}] perte {loss:.3f} acc {acc:.1f}%')

        torch.save({'classes': classes, 'state_dict': model.state_dict()}, MODEL_PATH)
        current_model = model.eval()
        class_names   = classes
        log('🎉 Modèle sauvegardé ! Prêt à jouer.')
        socketio.emit('training_done', {'classes': classes}, to=sid)

    except Exception as e:
        log(f'❌ Erreur : {e}')
        import traceback; traceback.print_exc()
    finally:
        is_training = False

# ── REST routes ───────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/collect', methods=['POST'])
def collect():
    data     = request.json
    cls_name = data['class'].strip()
    frame    = data['frame']          # data:image/jpeg;base64,…

    cls_dir = DATA_DIR / cls_name
    cls_dir.mkdir(parents=True, exist_ok=True)

    raw   = base64.b64decode(frame.split(',')[1])
    count = len(list(cls_dir.glob('*.jpg')))
    (cls_dir / f'frame_{count:05d}.jpg').write_bytes(raw)
    return jsonify({'count': count + 1})

@app.route('/delete_class', methods=['POST'])
def delete_class():
    cls_name = request.json.get('class', '').strip()
    cls_dir  = DATA_DIR / cls_name
    if cls_dir.exists():
        shutil.rmtree(cls_dir)
    return jsonify({'ok': True})

@app.route('/class_counts')
def class_counts():
    if not DATA_DIR.exists():
        return jsonify({})
    return jsonify({
        d.name: len(list(d.glob('*.jpg')))
        for d in DATA_DIR.iterdir() if d.is_dir()
    })

def _load_model_from_disk():
    """Charge gesture_model.pth en mémoire. weights=None : pas de téléchargement."""
    global current_model, class_names
    ckpt        = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = ckpt['classes']
    m           = mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, len(class_names)))
    m           = m.to(device)
    m.load_state_dict(ckpt['state_dict'])
    current_model = m.eval()

@app.route('/load_model', methods=['POST'])
def load_model_route():
    if not MODEL_PATH.exists():
        return jsonify({'ok': False, 'error': 'Aucun modèle sauvegardé'})
    _load_model_from_disk()
    return jsonify({'ok': True, 'classes': class_names})

@app.route('/model_status')
def model_status():
    return jsonify({
        'ready':   current_model is not None,
        'classes': class_names,
        'saved':   MODEL_PATH.exists(),
    })

# ── SocketIO events ───────────────────────────────────────────
@socketio.on('start_training')
def handle_train(data):
    if is_training:
        emit('log', {'msg': '⚠️ Entraînement déjà en cours…'})
        return
    classes = data.get('classes', [])
    epochs  = int(data.get('epochs', 15))
    if not classes:
        emit('log', {'msg': '❌ Définis au moins une classe !'})
        return
    threading.Thread(
        target=train_bg,
        args=(classes, epochs, request.sid),
        daemon=True,
    ).start()

@socketio.on('predict')
def handle_predict(data):
    if current_model is None:
        return
    try:
        raw = base64.b64decode(data['frame'].split(',')[1])
        img = Image.open(io.BytesIO(raw)).convert('RGB')
        t   = T_INFER(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(current_model(t), dim=1)[0].cpu().tolist()
        results = sorted(
            [{'label': class_names[i], 'prob': probs[i]} for i in range(len(class_names))],
            key=lambda x: -x['prob'],
        )
        emit('prediction', {'results': results})
    except Exception:
        pass

if __name__ == '__main__':
    print(f'Device : {device}')
    if MODEL_PATH.exists():
        print('Chargement du modèle sauvegardé…')
        _load_model_from_disk()
        print(f'✅ Modèle prêt — classes : {class_names}')
    print('Ouvre http://localhost:5050 dans ton navigateur')
    socketio.run(app, debug=False, port=5050, use_reloader=False, allow_unsafe_werkzeug=True)
