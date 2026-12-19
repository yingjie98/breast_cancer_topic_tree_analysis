"""Read-only inputs and per-run atomic I/O. No import of earlier experiments."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import re
import time
import tempfile
import numpy as np

BASE = Path(__file__).resolve().parent
CACHE = BASE / 'input'
BAD = BASE / 'input' / 'withdrawn.npy'
MODELS = ('R2', 'P1', 'P2', 'P3')

SOURCES = {
    "par.npy": "67c7ec41f2b01920aaefd013a5eace5019e9484cc82095a89f4e92dbb0aa29d4",
    "lev.npy": "afb4119218b1ee0b9a2d940bfb4588cdf38e07ce3e3f2d12ebf009f86cf3a9fe",
    "year.npy": "2862eb2de86489c82b326a674230fa8b1b7e5b023143b346ed2e64e2130e89c2",
    "pid.npy": "6ea459f6a9045f629ee1b38f48ae65469448e49676abf43acbd89d2f901c9a01",
    "X.npz": "a5ddbc9f0b0b660ce341f68da1fd2b5af689ca9ab9a7838fb3c045ab5fb63040",
    "withdrawn.npy": "e16a5ad080fd5ba81d21a2cc76545d9433419b4101b2b4b509c0ba32fdf1fa2b"
}

def require(ok, message):
    if not ok:
        raise ValueError(str(message))

def runpath(name):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', name), 'invalid run ID')
    p = BASE / 'runs' / name
    require(p.resolve() == p, 'unsafe path')
    return p

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

CFG = read(BASE/'settings.json')

def width_exponents():
    """Effective 1/W exponent actually used by each training route."""
    return np.asarray([
        CFG['beta'][j] if CFG['width_dilution'][name] else 0.0
        for j, name in enumerate(MODELS)
    ], dtype='d')

def comparison_models(winner):
    require(winner in MODELS, 'unknown validation winner')
    return ['R2'] if winner == 'R2' else ['R2', winner]

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def stable(*x):
    return hashlib.sha256('|'.join(map(str, x)).encode()).hexdigest()

def code_hashes():
    return {f.name:sha(f) for f in sorted(BASE.glob('*.py')) + [BASE/'settings.json']}

def verify_sources():
    for file,d in SOURCES.items():
        require(sha(BAD if file=='withdrawn.npy' else CACHE/file)==d, 'input changed: '+file)

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')

def log(*args):
    when=now()
    print(when, *args, flush=True)
    if _log_path is not None:
        with _log_path.open('a', encoding='utf8') as f:
            print(when,*args,file=f)

_log_path=None
def set_log(out):
    global _log_path
    _log_path=out/'events.log'

@contextmanager
def atomic(p, text=False):
    p = Path(p)
    require(p.resolve().is_relative_to(BASE/'runs'), 'outside runs')
    p.parent.mkdir(exist_ok=True, parents=True)
    opts = dict(mode='w', newline='', encoding='utf8') if text else dict(mode='wb')
    f = tempfile.NamedTemporaryFile(dir=p.parent, prefix='.part-', delete=False, **opts)
    try:
        with f:
            yield f
        for attempt in range(10):
            try:
                os.replace(f.name, p)
                break
            except PermissionError:
                if attempt==9:
                    raise
                time.sleep(.15)
    finally:
        Path(f.name).unlink(missing_ok=True)

def write(p,s):
    with atomic(p,True) as f:
        f.write(s)

def save(p,x):
    write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,
                       default=lambda a:a.tolist())+'\n')

def arr(p,x):
    with atomic(p) as f:
        np.save(f,x,allow_pickle=False)

def pack(p,**x):
    with atomic(p) as f:
        np.savez(f,**x)

def mmap(p):
    return np.load(p,allow_pickle=False,mmap_mode='r')

def table(p,df):
    with atomic(p,True) as f:
        f.write('\ufeff')
        df.to_csv(f,index=False,lineterminator='\n')

def marker(path,files,**details):
    data = {str(f.relative_to(path.parent)).replace('\\','/'):sha(f) for f in files}
    require(bool(data),'empty stage')
    save(path,dict(files=data,at=now(),**details))

def checked(path):
    for rel,h in read(path)['files'].items():
        f=path.parent/rel
        require(f.resolve().is_relative_to(path.parent.resolve()) and sha(f)==h, 'corrupt '+str(f))

def row_ids(papers, indices):
    """One row per (paper, known position), always in paper order."""
    size = (papers[indices]>=0).sum(axis=1)
    ii = np.repeat(indices, size)
    slots = np.arange(len(ii))-np.repeat(np.cumsum(size)-size,size)
    return np.stack([ii, slots, papers[ii,slots]],axis=1).astype(np.int32)
