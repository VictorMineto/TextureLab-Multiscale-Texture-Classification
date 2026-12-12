"""Download original datasets without redistributing the image archives."""
import argparse
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from texturelab import ROOT, dataset

URLS = {
    'kth': 'https://www.csc.kth.se/cvap/databases/kth-tips/kth_tips_col_200x200.tar',
    'dtd': 'https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz',
}

def download(name):
    target = ROOT / 'data' / ('KTH-TIPS' if name == 'kth' else 'dtd')
    if target.exists():
        dataset(name)
        return
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp = Path(tmp)
        archive = tmp / 'archive.tar'
        print(f'Downloading {URLS[name]}', flush=True)
        request = Request(URLS[name], headers={'User-Agent': 'TextureLab research benchmark'})
        with urlopen(request, timeout=120) as response, archive.open('wb') as out:
            shutil.copyfileobj(response, out)
        extracted = tmp / 'extracted'
        extracted.mkdir()
        with tarfile.open(archive, 'r:*') as tar:
            tar.extractall(extracted, filter='data')
        if name == 'dtd':
            candidates = [p.parent for p in extracted.rglob('train1.txt')
                          if p.parent.name == 'labels']
            if len(candidates) != 1:
                raise RuntimeError('Expected one DTD labels directory')
            shutil.move(str(candidates[0].parent), target)
        else:
            paths = [p for p in extracted.rglob('*.png') if 'scale' in p.stem.lower()]
            if len(paths) != 810:
                raise RuntimeError(f'Expected 810 KTH colour images, found {len(paths)}')
            target.mkdir()
            for p in paths:
                dest = target / p.parent.name / p.name
                dest.parent.mkdir(exist_ok=True)
                shutil.move(str(p), dest)
    print(dataset(name).groupby('split').size(), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=URLS)
    download(parser.parse_args().dataset)
