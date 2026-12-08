"""Use the same model builder and pinned upstream code as leaftip-bench."""
from importlib import util
from pathlib import Path
import hashlib
import subprocess
import sys


COMMITS = {
    'p2pnet': '5c91a81ca062b1c7fd3db3ad1c55b1c21f0a7455',
    'cltr': 'ab1b5e58eec4851cc629379abeeaceff908b48f4',
}


def training_builder(model, bench, upstream):
    bench, upstream = Path(bench).resolve(), Path(upstream).resolve()
    source = bench/'train_point_baseline.py'
    if not source.is_file():
        raise FileNotFoundError(f'Missing leaftip-bench builder: {source}')
    if not (upstream/'util'/'misc.py').is_file():
        raise FileNotFoundError(f'Missing upstream checkout: {upstream}')
    actual = subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'], text=True).strip()
    if actual != COMMITS[model]:
        raise ValueError(f'{model}: expected upstream {COMMITS[model]}, got {actual}')
    spec = util.spec_from_file_location('leaftip_bench_point_builder',source)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.insert(0,str(upstream))
    module.load_upstream_utils(upstream)
    return module.build_model, dict(upstream_commit=actual,
                                    builder_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
