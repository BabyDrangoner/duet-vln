"""File and ID conventions shared by the single prospective follow-up validation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT.parents[1]
PROJECT=RUNS.parent
ID='SR2-20261204-U08'
FOLDER=ROOT/'access'/ID
BASE=RUNS/'memoir-dual-world-pilot-20261203'
U03='SR2-20261203-U03'
U06='SR2-20261203-U06'
PARENT_MODEL='1d61693c0732db6b09f4223f1b426f128edde8b74bd99aa5f2393de93a039de6'
WEIGHTS=dict(author_tssm_checkpoint_file_sha256='8c91d263e806ca0e478fdb13d0a8489576fd3d4bd82d313de277e87c6dcb109d',
             loop6004_retained_checkpoint_file_sha256='0ff58edfc78023b68f7ebb785113d987d2ea1e1ff4a99ab920eeb5d33b0a8658',
             loop6004_composed_tensor_sha256=PARENT_MODEL,loop_e8_stop_file_sha256='55ecffba35d4cb3807037494d11b57ca13c171f4514f225fdc1d88c21ca0443d')


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    m=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            m.update(chunk)
    return m.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def put(p,obj):
    data=(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        if data!=p.read_bytes():raise ValueError(f'Existing immutable file differs: {p}')
        return
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
        name=stream.name
    try:os.link(name,p)
    finally:os.unlink(name)


def check_files(expected):
    for name,h in expected.items():
        path=(RUNS/name).resolve()
        if not path.is_relative_to(RUNS) or sha(path)!=h:
            raise ValueError(f'Frozen source or evidence mismatch: {name}')
