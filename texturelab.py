from pathlib import Path
from functools import lru_cache
import hashlib
import io
import re
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern
from skimage.filters import gabor
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
SIZE = 64
BLOCKS = ('pixels', 'lbp', 'gabor', 'scattering')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

def dataset(name, fold=1):
    if name == 'dtd':
        root = ROOT / 'data/dtd'
        rows = []
        for split in ('train', 'val', 'test'):
            for rel in (root / 'labels' / f'{split}{fold}.txt').read_text().splitlines():
                rel = rel.strip()
                if rel:
                    rows.append((root / 'images' / rel, rel.split('/')[0], split))
        df = pd.DataFrame(rows, columns=['path', 'label', 'split'])
        assert len(df) == 5640 and df.path.is_unique
    elif name == 'kth':
        root = ROOT / 'data/KTH-TIPS'
        paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in EXTENSIONS)
        df = pd.DataFrame({'path': paths, 'label': [p.parent.name for p in paths]})
        assert len(df) == 810 and df.label.nunique() == 10, 'Check KTH-TIPS directory layout'
        # Original filenames encode scale, pose and illumination.
        def scale_of(p):
            match = re.search(r'(?:^|[_-])scale[_-]?(\d+)', p.stem, re.I)
            if match:
                return int(match.group(1))
            raise ValueError(f'Cannot parse scale from {p.name}')
        scale = df.path.map(scale_of)
        levels = sorted(scale.unique())
        assert len(levels) == 9, 'Expected nine scales; check original filenames'
        assert (pd.crosstab(df.label, scale) == 9).all().all()
        df['split'] = np.where(scale.isin([levels[0], levels[-1]]), 'test',
                       np.where(scale == levels[4], 'val', 'train'))
    else:
        raise ValueError(name)
    if not all(p.is_file() for p in df.path):
        raise FileNotFoundError('Dataset files missing; see README.')
    return df.reset_index(drop=True)

def read_image(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB'))
    return resize(rgb, (SIZE, SIZE, 3), anti_aliasing=True).astype(np.float32)

@lru_cache(maxsize=1)
def scattering():
    from kymatio.numpy import Scattering2D
    return Scattering2D(J=3, shape=(SIZE, SIZE), L=4, max_order=2)

def describe(image, blocks=BLOCKS):
    gray = rgb2gray(image)
    out = {}
    if 'pixels' in blocks:
        out['pixels'] = resize(gray, (16, 16), anti_aliasing=True).ravel()
    if 'lbp' in blocks:
        histograms = []
        for channel in image.transpose(2, 0, 1):
            u = np.round(channel * 255).astype(np.uint8)
            for radius, neighbors in [(1, 8), (2, 16), (3, 24)]:
                codes = local_binary_pattern(u, neighbors, radius, method='uniform')
                h = np.bincount(codes.astype(int).ravel(), minlength=neighbors+2)
                histograms.append(h / h.sum())
        out['lbp'] = np.concatenate(histograms)
    if 'gabor' in blocks:
        values = []
        for freq in (.1, .2, .3):
            for theta in np.arange(4) * np.pi / 4:
                real, imag = gabor(gray, frequency=freq, theta=theta)
                mag = np.hypot(real, imag)
                values.extend([mag.mean(), mag.std()])
        out['gabor'] = np.asarray(values)
    if 'scattering' in blocks:
        coeffs = scattering()(np.ascontiguousarray(image.transpose(2, 0, 1)))
        out['scattering'] = coeffs.mean(axis=(-2, -1)).ravel()
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}

def corrupt(image, kind, level, rng):
    if kind == 'noise':
        result = image + rng.normal(0, level, image.shape)
    elif kind == 'blur':
        result = gaussian_filter(image, sigma=(level, level, 0))
    elif kind == 'rotation':
        result = rotate(image, level, axes=(0, 1), reshape=False, mode='reflect', order=1)
    elif kind == 'brightness':
        result = image * level
    elif kind == 'jpeg':
        buffer = io.BytesIO()
        Image.fromarray(np.round(image*255).astype(np.uint8)).save(buffer, format='JPEG', quality=int(level))
        buffer.seek(0)
        with Image.open(buffer) as im:
            result = np.asarray(im.convert('RGB')) / 255.
    else:
        raise ValueError(kind)
    return np.clip(result, 0, 1).astype(np.float32)

def features(paths, blocks=BLOCKS, perturb=None):
    cache = ROOT / 'cache'
    cache.mkdir(exist_ok=True)
    rows = {b: [] for b in blocks}
    for path in paths:
        path = Path(path)
        key = hashlib.sha256(path.read_bytes() + repr((SIZE, tuple(blocks), perturb, SEED, 'v1')).encode()).hexdigest()
        target = cache / f'{key}.npz'
        if target.exists():
            with np.load(target) as saved:
                values = {b: saved[b] for b in blocks}
        else:
            image = read_image(path)
            if perturb is not None:
                image = corrupt(image, *perturb, np.random.default_rng(int(key[:8], 16)))
            values = describe(image, blocks)
            np.savez_compressed(target, **values)
        for b in blocks:
            rows[b].append(values[b])
    return {b: np.stack(v) for b, v in rows.items()}

def matrix(data, blocks):
    return np.concatenate([data[b] for b in blocks], axis=1)

def classifier(name, classes, pca=False):
    models = {
        'logistic': LogisticRegression(max_iter=2000, random_state=SEED),
        'svm': SVC(C=10, gamma='scale'),
        'forest': RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=2),
        'xgb': XGBClassifier(n_estimators=150, max_depth=4, learning_rate=.1,
                             tree_method='hist', device='cpu', n_jobs=2,
                             objective='multi:softprob', num_class=classes,
                             random_state=SEED, eval_metric='mlogloss')
    }
    steps = [StandardScaler()]
    if pca:
        steps.append(PCA(n_components=.95, svd_solver='full'))
    return make_pipeline(*steps, models[name])

def evaluate(model, x, y):
    start = time.perf_counter()
    pred = model.predict(x)
    return {'accuracy': accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro'),
            'inference_ms': 1000*(time.perf_counter()-start)/len(y)}

CONFIGS = [
    ('pixels', ('pixels',), 'logistic', False),
    ('LBP', ('lbp',), 'svm', False),
    ('Gabor', ('gabor',), 'svm', False),
    ('Scattering', ('scattering',), 'svm', False),
    ('LBP + scattering SVM', ('lbp', 'scattering'), 'svm', False),
    ('LBP XGB', ('lbp',), 'xgb', False),
    ('Scattering XGB', ('scattering',), 'xgb', False),
    ('LBP + scattering', ('lbp', 'scattering'), 'xgb', False),
    ('LBP + scattering + PCA', ('lbp', 'scattering'), 'xgb', True),
    ('Fusion SVM', ('lbp', 'gabor', 'scattering'), 'svm', True),
    ('Fusion RF', ('lbp', 'gabor', 'scattering'), 'forest', True),
]
