"""Evaluate the frozen fidelity models with exact GPU depolarizing noise."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml
from qiskit_aer.noise import NoiseModel, depolarizing_error

from classical import ap, pr_auc
from classical.ocsvm import labels
from experiments import run as runner
from experiments.fast_gpu import Checkpoint, scientific
from experiments.noisy_tn import NoisyProbability
from quantum.encoding import Encoder
from utils.cache import Cache, key
from utils.logs import Log, versions as runtime_versions


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PACKAGES = ('cuquantum-python-cu12', 'cupy-cuda12x', 'cutensornet-cu12',
                   'cutensor-cu12', 'qiskit-aer-gpu')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class BackendConfig(Model):
    engine: Literal['direct_density_tensor_network']
    device: Literal['GPU']
    precision: Literal['double']
    mode: Literal['exact']
    shots: None
    basis_gates: list[str]
    optimization_level: Literal[0]
    memory_limit: str

    @model_validator(mode='after')
    def basis(self):
        if self.basis_gates != ['u','cx']:
            raise ValueError('Noisy direct engine requires the fixed u/cx basis')
        return self


class NoiseConfig(Model):
    kind: Literal['depolarizing']
    single_qubit: float = Field(ge=0, le=1)
    two_qubit: float = Field(ge=0, le=1)
    readout: Literal[False]


class Config(Model):
    source_config: str
    source_config_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    evaluation: Literal['frozen_models_test_only']
    backend: BackendConfig
    noise: NoiseConfig
    checkpoint_every: int = Field(gt=0)
    log_interval: float = Field(gt=0)
    cache: str
    output: str


def prepare_frozen(path, expected_sha256):
    """Verify the frozen model and data before applying noise in the GPU engine."""
    from experiments.run_test import Config as FrozenConfig, load_reference
    path = Path(path).resolve()
    source = path.read_bytes()
    # Git can check out the same YAML with CRLF on Windows.
    hashes = {sha256(source).hexdigest(), sha256(source.replace(b'\r\n', b'\n')).hexdigest()}
    if expected_sha256 not in hashes:
        raise ValueError('Frozen config changed; expected source_config_sha256 differs')
    base = FrozenConfig.model_validate(yaml.safe_load(source))
    qcfg = base.quantum
    if qcfg.kernel.kind != 'fidelity' or qcfg.backend.mode != 'exact' or qcfg.backend.noisy:
        raise ValueError('Source must define the original exact noiseless fidelity model')
    parts = []
    selected_ids = set()
    for split in base.splits:
        model, reference = load_reference(split,base,path.parent)
        with np.load(path.parent/split.data,allow_pickle=False) as file:
            raw_test = file['X_test'].copy()
            test_ids = runner.ids(file,'test',len(raw_test)).copy()
            features = file['feature_names'].copy()
            y = labels(file['y_test'],len(raw_test)).copy()
        runner.disjoint(reference['train_ids'],reference['val_ids'],test_ids)
        encoder = Encoder(qcfg.scale,qcfg.n_features).fit(reference['train'])
        selected_ids.update(reference['train_ids'].astype(str))
        selected_ids.update(reference['val_ids'].astype(str))
        parts.append(dict(split=split.id,model=model,
            train=encoder.transform(reference['train']),test=encoder.transform(raw_test),
            train_ids=reference['train_ids'],test_ids=test_ids,features=features,labels=y,
            source_kernel_key=split.reference,model_sha256=digest(path.parent/split.model),
            dataset_sha256=digest(path.parent/split.data)))
    for part in parts:
        part['selection_overlap'] = sum(i in selected_ids for i in part['test_ids'].astype(str))
    selection = dict(quantum=qcfg.model_dump(mode='json'),params=base.svm.model_dump(),
                     rule='Frozen model and settings from the supplied test config',
                     source_config=str(path),source_config_sha256=expected_sha256)
    return qcfg, selection, parts


def noise_model(cfg):
    model = NoiseModel()
    model.add_all_qubit_quantum_error(depolarizing_error(cfg.noise.single_qubit,1),['u'])
    model.add_all_qubit_quantum_error(depolarizing_error(cfg.noise.two_qubit,2),['cx'])
    return model


def evaluate(cfg, source, qcfg, selection, prepared, versions, cache, log,
             engine_factory=NoisyProbability):
    implementation = {name:digest(ROOT/name) for name in (
        'experiments/noisy_tn.py','experiments/test_noisy_gpu.py',
        'experiments/fast_gpu.py','quantum/encoding.py','quantum/maps.py')}
    rows = []
    for part in prepared:
        split = part['split']
        identity = dict(kind='frozen-model-noisy-test', scientific_config=scientific(qcfg),
            estimator='exact noisy overlap return probability', noise=cfg.noise.model_dump(),
            basis_gates=['u','cx'], optimization_level=0, mode='exact',shots=None,
            source_kernel_key=part['source_kernel_key'],precision='double',
            engine='cuTensorNet Qiskit channel contraction',versions=versions,
            implementation=implementation)
        name = key(identity,{k:part[k] for k in ('train','test','train_ids','test_ids','features')})
        hit = cache.get(name)
        if hit is None:
            checkpoint = Checkpoint(cache.path/'fast-checkpoints'/(name+'.sqlite'),
                                    identity,cfg.checkpoint_every)
            try:
                with engine_factory(qcfg,cfg.noise.single_qubit,cfg.noise.two_qubit,
                                    memory_limit=cfg.backend.memory_limit) as engine:
                    log.record('compiled',dict(split=split,gate_counts=engine.gate_counts,
                        noise_after_every_gate=True),f'[{split}] Noisy GPU network ready')
                    with log.stage(f'[{split}/test] Noisy kernel',event='kernel_progress',split=split) as progress:
                        matrix, stats = checkpoint.matrix('test',part['test'],part['train'],engine,progress)
                stats['engine'] = 'cuTensorNet Qiskit channel contraction'
            finally:
                checkpoint.close()
            arrays = dict(test=matrix,test_ids=part['test_ids'],train_ids=part['train_ids'])
            cache.put(name,arrays,dict(identity=identity,test=stats))
        else:
            arrays,_ = hit
            matrix = arrays['test']
            log.record('test_cache',dict(split=split,key=name),f'[{split}/test] Complete noisy kernel cache hit')
        np.testing.assert_array_equal(arrays['test_ids'],part['test_ids'])
        np.testing.assert_array_equal(arrays['train_ids'],part['train_ids'])
        if matrix.shape != (len(part['test']),len(part['train'])) or not np.isfinite(matrix).all():
            raise ValueError('Invalid noisy test kernel')
        scores = part['model'].score(matrix)
        score_path = log.arrays(f'scores/{split}-test.npz',ids=part['test_ids'],labels=part['labels'],scores=scores)
        row = dict(split=split,test_ap=ap(part['labels'],scores),test_pr_auc=pr_auc(part['labels'],scores),
            n_test=len(scores),fraud=int(part['labels'].sum()),kernel_key=name,
            source_kernel_key=part['source_kernel_key'],model_sha256=part['model_sha256'],
            dataset_sha256=part['dataset_sha256'],test_ids_in_selection_data=part['selection_overlap'],
            scores=str(score_path.relative_to(log.path)))
        rows.append(row)
        log.table('results.csv',rows)
        log.record('test',row,f"[{split}] Noisy test | AP={row['test_ap']:.4f} PR-AUC={row['test_pr_auc']:.4f}")
    summary = dict(source_config=str(source),selection=selection,noise=cfg.noise.model_dump(),
        backend=cfg.backend.model_dump(),splits=rows,
        mean_test_ap=float(np.mean([r['test_ap'] for r in rows])),
        mean_test_pr_auc=float(np.mean([r['test_pr_auc'] for r in rows])),
        refitted=False,tuned_on_test=False,
        limitation='Original test splits overlap training/validation in other splits; these are not globally independent held-out data.')
    log.write('summary.json',summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check-only',action='store_true')
    group.add_argument('--smoke',action='store_true',help='two noisy pairs per split; no test scores')
    args = parser.parse_args()
    path = args.config.resolve()
    cfg = Config.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
    source = (path.parent/cfg.source_config).resolve()
    qcfg, selection, parts = prepare_frozen(source,cfg.source_config_sha256)
    print(f"Frozen source={source} | {qcfg.map.options} | reps={qcfg.map.reps} | {qcfg.n_qubits} qubits | bandwidth={qcfg.scale.bandwidth} | nu={selection['params']['nu']}",flush=True)
    print(f'Noise after every u/cx gate in both overlap halves | single-qubit={cfg.noise.single_qubit} two-qubit={cfg.noise.two_qubit} | exact channel average | no shots/readout noise',flush=True)
    for part in parts:
        print(f"PASS {part['split']} | frozen model and data verified | train={len(part['train'])} test={len(part['test'])} | cross-split selection overlap={part['selection_overlap']}",flush=True)
    if args.check_only:
        print('Preflight passed. No test kernels or test scores computed.',flush=True)
        return
    try:
        import fcntl
    except ImportError:
        raise SystemExit('Noisy scoring requires the Linux CUDA environment.') from None
    import cupy as cp
    versions = {**runtime_versions(), **{package: version(package) for package in ENGINE_PACKAGES}}
    gpu = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    cache = Cache((path.parent/cfg.cache).resolve())
    with (cache.path/'fast-gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another noisy test is using this cache') from None
        if args.smoke:
            for part in parts:
                with NoisyProbability(qcfg,cfg.noise.single_qubit,cfg.noise.two_qubit,
                                      memory_limit=cfg.backend.memory_limit) as engine:
                    started = perf_counter()
                    values = [engine.probability(part['test'][i],part['train'][i]) for i in range(2)]
                    print(f"PASS {part['split']} | {gpu} | 2 noisy probabilities={values} | seconds={perf_counter()-started:.3f}",flush=True)
            return
        log = Log.create((path.parent/cfg.output).resolve(),cfg.log_interval)
        log.write('config.json',dict(path=str(path),config=cfg.model_dump()))
        log.write('selection.json',selection)
        log.write('base-config.json',yaml.safe_load(source.read_text(encoding='utf-8')))
        (log.path/'base-config.yaml').write_bytes(source.read_bytes())
        log.write('execution.json',dict(engine='cuTensorNet Qiskit channel contraction',
            device='GPU',gpu_name=gpu,precision='double',mode='exact',shots=None,
            noise_model=noise_model(cfg).to_dict(serializable=True),
            versions=versions,source_config=str(source),source_config_file_sha256=digest(source),
            code=runner.code(),refitted=False))
        start = perf_counter()
        log.record('experiment',dict(status='started'),f'Noisy GPU test started | {gpu} | output={log.path}')
        try:
            evaluate(cfg,source,qcfg,selection,parts,versions,cache,log)
        except BaseException as error:
            log.record('experiment',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=str(error)))
            raise
        log.record('experiment',dict(status='ok',seconds=perf_counter()-start),f'Noisy GPU test completed | output={log.path}')


if __name__ == '__main__':
    main()
