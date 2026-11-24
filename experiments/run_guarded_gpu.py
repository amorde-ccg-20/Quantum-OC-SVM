"""Run a benchmarked GPU sweep, stopping if sustained throughput loses to CPU."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import yaml

from experiments import run as runner
from experiments.direct_tn import DirectFidelity
from experiments.fast_gpu import FastPairs,scientific,validate


class PerformanceStop(KeyboardInterrupt):
    pass


class SpeedGuard:
    def __init__(self,cfg,cpu_seconds_per_pair,window=512,**kwargs):
        self.inner=DirectFidelity(cfg,**kwargs)
        self.cpu_rate=cpu_seconds_per_pair
        self.window=window
        self.calls=0
        self.start=None
        self.strikes=0
        self.label=f'reps={cfg.map.reps} bandwidth={cfg.scale.bandwidth}'

    def probability(self,x,y):
        if self.start is None:
            self.start=perf_counter()
        value=self.inner.probability(x,y)
        self.calls+=1
        if self.calls%self.window==0:
            elapsed=perf_counter()-self.start
            rate=elapsed/self.window
            self.strikes=self.strikes+1 if rate>=self.cpu_rate else 0
            if self.strikes:
                print(f'Speed guard | {self.label} | GPU={rate:.5f}s/pair CPU reference={self.cpu_rate:.5f}s/pair | slow windows={self.strikes}/2',flush=True)
            if self.strikes>=2:
                raise PerformanceStop(f'Stopped GPU: {self.label} was slower than CPU for two consecutive {self.window}-pair windows. Checkpoint preserved.')
            self.start=perf_counter()
        return value

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.inner.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--benchmark-report',required=True,type=Path)
    args=parser.parse_args()
    path=args.config.resolve()
    report_path=args.benchmark_report.resolve()
    report=json.loads(report_path.read_text())
    if not report['all_gpu_faster']:
        raise SystemExit('Not starting GPU sweep: benchmark has slower GPU cases')
    if sha256(path.read_bytes()).hexdigest()!=report['config_sha256'][str(path)]:
        raise SystemExit('GPU config changed after benchmark; benchmark it again')
    cpu_path=Path(report['cpu_config'])
    if sha256(cpu_path.read_bytes()).hexdigest()!=report['config_sha256'][str(cpu_path)]:
        raise SystemExit('CPU reference config changed after benchmark')
    cfg=runner.Config.model_validate(yaml.safe_load(path.read_text()))
    if cfg.source!='quantum' or cfg.test:
        raise SystemExit('Expected a quantum validation-only config')
    cases,_,_=runner.plan(cfg,path.parent)
    rates={json.dumps(r['scientific_config'],sort_keys=True):r['cpu_seconds_per_pair'] for r in report['results']}
    for q in cases:
        validate(q)
        if json.dumps(scientific(q),sort_keys=True) not in rates:
            raise SystemExit('An unbenchmarked candidate was found')
    def factory(q,**kwargs):
        return SpeedGuard(q,rates[json.dumps(scientific(q),sort_keys=True)],**kwargs)
    repo=Path(__file__).resolve().parents[1]
    sources=list((repo/'results').glob('*/kernel-cache'))
    pairs=FastPairs(precision='double',checkpoint_every=32,reuse_dirs=sources,
                    memory_limit='2GiB',engine_factory=factory)
    cache=(path.parent/cfg.cache).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    import cupy as cp
    execution=dict(engine='cuTensorNet direct amplitude',device='GPU',
        gpu_name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        precision='double',memory_limit='2GiB',checkpoint_every=32,cpu_reuse=True,
        versions=pairs.engine_versions,benchmark_report=str(report_path),
        benchmark_sha256=sha256(report_path.read_bytes()).hexdigest(),
        speed_guard=dict(window_pairs=512,stop_after_slow_windows=2))
    with (cache/'fast-gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another direct GPU run is using this cache') from None
        print(f"Guarded GPU sweep | {execution['gpu_name']} | all {len(cases)} candidates benchmarked faster than CPU",flush=True)
        try:
            runner.run(path,120,pair_fn=pairs,execution=execution)
        except PerformanceStop as reason:
            print(str(reason),flush=True)
            raise SystemExit(2) from None


if __name__=='__main__':
    main()
