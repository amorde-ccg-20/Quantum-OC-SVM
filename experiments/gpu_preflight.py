"""GPU readiness checks only: never submits a simulator job."""
import argparse
from importlib.metadata import PackageNotFoundError,version
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def check(cfg,root,kernels):
    gpu=[q for q in kernels if q is not None and q.backend.options.get('device')=='GPU']
    if not gpu:
        return
    print('GPU preflight | checking environment and inputs (no simulation)',flush=True)
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=index,name,driver_version,memory.free,utilization.gpu',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
    except (OSError,subprocess.SubprocessError) as error:
        raise RuntimeError(f'GPU preflight: nvidia-smi failed: {error}') from error
    if not result.stdout.strip():
        raise RuntimeError('GPU preflight: NVIDIA driver reported no GPUs')
    print(f"PASS NVIDIA | index, model, driver, free MiB, utilization %: {result.stdout.strip()}",flush=True)

    from quantum.backends import Backend
    import qiskit_aer
    packages={}
    for name in ('qiskit','qiskit-aer','qiskit-aer-gpu'):
        try:
            packages[name]=version(name)
        except PackageNotFoundError:
            packages[name]='not installed as this distribution'
    available=qiskit_aer.AerSimulator()
    for q in gpu:
        if 'GPU' not in available.available_devices() or q.backend.method not in available.available_methods():
            raise RuntimeError(f'GPU preflight: installed Aer does not advertise GPU/{q.backend.method} support')
        Backend(q.backend)  # Validate the selected options without calling run().
    print(f'PASS Aer | Python={sys.version.split()[0]} | module={qiskit_aer.__version__} | {packages}',flush=True)
    for q in gpu:
        print(f"PASS Config | {q.n_qubits} qubits | {q.backend.method}/GPU | batch={q.backend.batch} | precision={q.backend.options.get('precision','double')}",flush=True)

    # Reuse the runner's validation instead of maintaining another implementation.
    from experiments.run import inputs,array,labels,ids,disjoint
    import numpy as np
    quiet=SimpleNamespace(record=lambda *args,**kwargs:None)
    for split in cfg.splits:
        data,_=inputs(split,cfg,root,quiet)
        if any(q.n_features!=len(data['features']) for q in gpu):
            raise RuntimeError(f'GPU preflight: {split.id} feature count does not match the quantum config')
        if cfg.test:
            with np.load(root/split.data,allow_pickle=False) as file:
                test=array(file['X_test'])
                if test.shape[1]!=len(data['features']):
                    raise RuntimeError(f'GPU preflight: {split.id} test feature count mismatch')
                labels(file['y_test'],len(test))
                disjoint(data['train_ids'],data['val_ids'],ids(file,'test',len(test)))
        n,m=len(data['train']),len(data['val'])
        print(f'PASS Inputs | {split.id} | train={n} val={m} features={len(data["features"])}',flush=True)

    for name in ('cache','output'):
        directory=(root/getattr(cfg,name)).resolve()
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=directory) as probe:
            probe.write(b'preflight')
            probe.flush()
        free=shutil.disk_usage(directory).free
        if free<=0:
            raise RuntimeError(f'GPU preflight: no free disk space at {directory}')
        print(f'PASS {name} | writable | free={free//(1<<20)} MiB | {directory}',flush=True)
    print('GPU preflight PASSED | execution speed/hangs have not been tested',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    try:
        import yaml
        from experiments.run import Config,plan
        path=Path(args.config).resolve()
        cfg=Config.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
        kernels,_,_=plan(cfg,path.parent)
        if not any(q is not None and q.backend.options.get('device')=='GPU' for q in kernels):
            raise ValueError('the selected config does not contain a GPU experiment')
        check(cfg,path.parent,kernels)
    except Exception as error:
        print(f'GPU preflight FAILED | {type(error).__name__}: {error}',flush=True)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
