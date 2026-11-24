"""GPU-only direct-contraction sweep, with CPU result reuse and SQLite checkpoints."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import yaml

from experiments import run as runner
from experiments.direct_tn import DirectFidelity
from quantum.config import Config as QuantumConfig
from quantum.encoding import Encoder
from utils.cache import Cache,key


def scientific(cfg):
    return {name:cfg.model_dump(mode="json")[name] for name in ("n_features","n_qubits","scale","map","kernel")}


def validate(cfg):
    if cfg.kernel.kind!="fidelity" or cfg.backend.mode!="exact" or cfg.backend.noisy:
        raise ValueError("direct GPU runner supports exact noiseless fidelity only")
    if cfg.backend.kind!="aer" or cfg.backend.options.get("device")!="GPU":
        raise ValueError("the supplied sweep must explicitly select GPU")


def reusable(directory,qcfg,data,stamp):
    """Find an integrity-checked CPU result for the identical circuit and input data."""
    for path in sorted(Path(directory).glob("*.json")):
        try:
            meta=json.loads(path.read_text());identity=meta.get("identity",{})
            source=identity.get("config")
            if source is None or identity.get("source")!="quantum":
                continue
            old=QuantumConfig.model_validate(source)
            if scientific(old)!=scientific(qcfg):
                continue
            if old.backend.mode!="exact" or old.backend.noisy or old.backend.options.get("device")!="CPU" or old.backend.options.get("precision","double")!="double":
                continue
            if any(identity.get("code",{}).get(name)!=digest for name,digest in stamp.items() if name.startswith("quantum/") or name=="utils/cache.py"):
                continue
            if identity.get("versions",{}).get("qiskit")!=version("qiskit"):
                continue
            # Reconstruct the original key from the current inputs. IDs, feature
            # ordering AND actual standardized feature values must all match.
            if key(identity,data)!=path.stem:
                continue
            result=Cache(path.parent).get(path.stem)
            if result is not None:
                arrays,origin=result
                if arrays["train"].shape!=(len(data["train"]),len(data["train"])) or arrays["val"].shape!=(len(data["val"]),len(data["train"])):
                    raise ValueError("reused matrix dimensions do not match inputs")
                return arrays,origin,{"path":str(path.resolve()),"key":path.stem,"device":"CPU","method":old.backend.method}
        except (json.JSONDecodeError,KeyError):
            continue
    return None


class Checkpoint:
    def __init__(self,path,identity,every=32):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path)
        self.every=every
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS entries (part TEXT NOT NULL, idx INTEGER NOT NULL, value REAL NOT NULL CHECK(value>=0 AND value<=1), PRIMARY KEY(part,idx))")
        encoded=json.dumps(identity,sort_keys=True,allow_nan=False)
        existing=self.db.execute("SELECT value FROM metadata").fetchone()
        if existing is None:
            self.db.execute("INSERT INTO metadata VALUES (?)",(encoded,));self.db.commit()
        elif existing[0]!=encoded:
            self.db.close();raise ValueError("checkpoint identity mismatch")

    def matrix(self,part,x,y,engine,progress=None):
        start=perf_counter();same=part=="train"
        n,m=len(x),len(y)
        coords=list(zip(*np.triu_indices(n,1))) if same else None
        total=len(coords) if same else n*m
        done=dict(self.db.execute("SELECT idx,value FROM entries WHERE part=?",(part,)))
        if any(i<0 or i>=total or not np.isfinite(v) for i,v in done.items()):
            raise ValueError("invalid checkpoint entry")
        matrix=np.eye(n) if same else np.empty((n,m))
        resumed=len(done);new=0
        def report():
            if progress:
                progress(dict(completed_entries=resumed+new,total_entries=total,percent=100*(resumed+new)/total if total else 100,new_entries=new,resumed_entries=resumed))
        report()
        try:
            for index in range(total):
                row,col=coords[index] if same else divmod(index,m)
                if index in done:
                    value=done[index]
                else:
                    value=float(engine.probability(x[row],y[col]))
                    if not np.isfinite(value) or not 0<=value<=1:
                        raise ValueError("invalid kernel entry")
                    self.db.execute("INSERT INTO entries VALUES (?,?,?)",(part,index,value))
                    new+=1
                    if new%self.every==0:
                        self.db.commit()
                matrix[row,col]=value
                if same:
                    matrix[col,row]=value
                report()
        finally:
            self.db.commit()  # Also preserve the last batch on Ctrl+C or error.
        return matrix,dict(seconds=perf_counter()-start,shape=list(matrix.shape),new_entries=new,resumed_entries=resumed,device="GPU",engine="cuTensorNet direct amplitude")

    def close(self):
        self.db.commit();self.db.close()


class FastPairs:
    def __init__(self,precision="double",checkpoint_every=32,reuse_dirs=(),memory_limit="2GiB",reuse=True,engine_factory=DirectFidelity):
        self.precision=precision;self.checkpoint_every=checkpoint_every
        self.reuse_dirs=tuple(Path(p) for p in reuse_dirs)
        self.memory_limit=memory_limit;self.reuse=reuse;self.engine_factory=engine_factory
        self.engine_versions={p:version(p) for p in ("cuquantum-python-cu12","cupy-cuda12x","cutensornet-cu12","cutensor-cu12","numpy","qiskit")}
        self.implementation={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name("direct_tn.py"))}

    def __call__(self,split,cfg,qcfg,root,cache,log,stamp):
        validate(qcfg)
        data,y=runner.inputs(split,cfg,root,log)
        identity=dict(source="quantum",split=split.id,scientific_config=scientific(qcfg),engine="cuTensorNet direct amplitude",precision=self.precision,versions=self.engine_versions,implementation=self.implementation,code={k:v for k,v in stamp.items() if k.startswith("quantum/") or k=="utils/cache.py"})
        name=key(identity,data)
        hit=cache.get(name)
        if hit is not None:
            arrays,origin=hit
            log.record("fast_cache",dict(split=split.id,key=name,cached=True,provenance=origin.get("execution")),f"[{split.id}] Complete fast-run kernel cache hit")
            return name,arrays,origin,data,y
        encoder=Encoder(qcfg.scale,qcfg.n_features).fit(data["train"])
        train=encoder.transform(data["train"]);val=encoder.transform(data["val"])
        reuse=None
        if self.reuse and self.precision=="double":
            for directory in (cache.path,*self.reuse_dirs):
                reuse=reusable(directory,qcfg,data,stamp)
                if reuse is not None:
                    break
        with self.engine_factory(qcfg,precision=self.precision,memory_limit=self.memory_limit) as engine:
            if reuse is not None:
                arrays,old,source=reuse
                # Spot-check a few entries with the NEW GPU implementation before
                # accepting an existing CPU matrix. Provenance remains CPU.
                for part,i,j in (("train",0,1),("train",0,len(train)-1),("val",0,0)):
                    x=train if part=="train" else val
                    np.testing.assert_allclose(engine.probability(x[i],train[j]),arrays[part][i,j],rtol=1e-7,atol=1e-10)
                origin={"identity":identity,"execution":{"kind":"reused CPU kernel","source":source,"gpu_spot_checks":3},"train":old["train"],"val":old["val"],"diagnostics":old["diagnostics"]}
                log.record("cpu_reuse",dict(split=split.id,key=name,source=source),f"[{split.id}] Reused verified CPU kernel | {qcfg.map.options}")
            else:
                checkpoint=Checkpoint(cache.path/"fast-checkpoints"/(name+".sqlite"),identity,self.checkpoint_every)
                try:
                    with runner.kernel_progress(log,split,name,"train") as progress:
                        kt,ts=checkpoint.matrix("train",train,train,engine,progress)
                    with runner.kernel_progress(log,split,name,"val") as progress:
                        kv,vs=checkpoint.matrix("val",val,train,engine,progress)
                finally:
                    checkpoint.close()
                arrays=dict(train=kt,val=kv,train_ids=data["train_ids"],val_ids=data["val_ids"],features=data["features"])
                origin=dict(identity=identity,execution={"kind":"GPU direct tensor contraction","precision":self.precision,"checkpoint":str(checkpoint.path.resolve())},train=ts,val=vs,diagnostics=runner.diagnostics(kt))
        cache.put(name,arrays,origin)
        log.record("fast_kernel",dict(split=split.id,key=name,execution=origin["execution"]),f"[{split.id}] Kernel ready | {origin['execution']['kind']}")
        return name,arrays,origin,data,y


def benchmark(path,pairs,precision,memory_limit):
    from quantum.backends import Backend
    from quantum.maps import FeatureMap
    cfg=runner.Config.model_validate(yaml.safe_load(path.read_text()))
    if cfg.test:
        raise ValueError("benchmark requires test=false")
    configs,_,_=runner.plan(cfg,path.parent)
    with np.load(path.parent/cfg.splits[0].data,allow_pickle=False) as d:
        x=d["X_train"].copy();v=d["X_val"].copy()
    results=[];rng=np.random.default_rng(42)
    for q in configs:
        validate(q)
        encoder=Encoder(q.scale,q.n_features).fit(x)
        train=encoder.transform(x);val=encoder.transform(v)
        selected=[(int(a),int(b)) for a,b in zip(rng.integers(len(val),size=pairs),rng.integers(len(train),size=pairs))]
        started=perf_counter()
        with DirectFidelity(q,precision=precision,memory_limit=memory_limit) as engine:
            output=[engine.probability(val[a],train[b]) for a,b in selected]
            engine.cp.cuda.get_current_stream().synchronize()
            seconds=perf_counter()-started
            used=engine.cp.get_default_memory_pool().used_bytes()
        fmap=FeatureMap(q.map,q.n_features,q.n_qubits)
        reference_cfg=q.backend.model_copy(update=dict(method="matrix_product_state",max_memory_mb=4096,batch=1,options=dict(device="CPU",precision="double",max_parallel_threads=1,max_parallel_experiments=1,matrix_product_state_truncation_threshold=0.0)))
        expected=Backend(reference_cfg).prob([fmap.bind(val[a]).compose(fmap.bind(train[b]).inverse()) for a,b in selected[:min(3,pairs)]])
        np.testing.assert_allclose(output[:len(expected)],expected,rtol=1e-7 if precision=="double" else 2e-3,atol=1e-10 if precision=="double" else 1e-5)
        row=dict(paulis=q.map.options.get("paulis"),pairs=pairs,seconds_including_setup=seconds,seconds_per_pair=seconds/pairs,cupy_pool_bytes=used,max_reference_absolute_error=float(np.max(np.abs(np.asarray(output[:len(expected)])-expected))),precision=precision)
        results.append(row);print(json.dumps(row),flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--precision",choices=("double","single"),default="double")
    parser.add_argument("--checkpoint-every",type=int,default=32)
    parser.add_argument("--memory-limit",default="2GiB")
    parser.add_argument("--log-interval",type=float,default=120)
    parser.add_argument("--no-reuse",action="store_true",help="recompute instead of importing completed CPU kernels")
    parser.add_argument("--benchmark",action="store_true",help="small correctness/timing sample, not a full sweep")
    parser.add_argument("--pairs",type=int,default=32,help="benchmark pairs per candidate")
    args=parser.parse_args()
    if args.checkpoint_every<1 or args.pairs<1:
        parser.error("checkpoint-every and pairs must be positive")
    path=args.config.resolve()
    cfg=runner.Config.model_validate(yaml.safe_load(path.read_text()))
    if cfg.source!="quantum" or cfg.test:
        parser.error("direct GPU runner requires a quantum config with test=false")
    configs,_,_=runner.plan(cfg,path.parent)
    for q in configs:
        validate(q)
    import fcntl
    lock_dir=(path.parent/cfg.cache).resolve();lock_dir.mkdir(parents=True,exist_ok=True)
    with (lock_dir/"fast-gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another direct-GPU sweep is using this cache; run one at a time") from None
        if args.benchmark:
            benchmark(path,args.pairs,args.precision,args.memory_limit)
            return
        repo=Path(__file__).resolve().parents[1]
        sources=[p for p in (repo/"results").glob("*/kernel-cache")]
        pairs=FastPairs(args.precision,args.checkpoint_every,sources,args.memory_limit,not args.no_reuse)
        import cupy as cp
        gpu_name=cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        execution=dict(engine="cuTensorNet direct amplitude",device="GPU",gpu_name=gpu_name,precision=args.precision,memory_limit=args.memory_limit,checkpoint_every=args.checkpoint_every,cpu_reuse=not args.no_reuse and args.precision=="double",versions=pairs.engine_versions)
        print(f"Direct GPU kernel engine | {gpu_name} | {args.precision} precision | checkpoint every {args.checkpoint_every} new entries",flush=True)
        runner.run(path,args.log_interval,pair_fn=pairs,execution=execution)


if __name__=="__main__":
    main()
