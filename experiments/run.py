from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any,Literal
import argparse
import numpy as np
import yaml
from pydantic import BaseModel,ConfigDict,Field,model_validator
from classical import Config as SvmCfg
from classical import SVM,ap,pr_auc
from classical.ocsvm import array,labels
from utils.cache import Cache,key
from utils.config import Choice,catalog,resolve,sweep
from utils.logs import Log,versions

class Model(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)

class Matrices(Model):
    train:str
    val:str
    test:str|None

class Split(Model):
    id:str=Field(min_length=1)
    data:str
    matrices:Matrices|None

class Config(Model):
    source:Literal["quantum","precomputed"]
    quantum:str|None
    quantum_grid:dict[str,list[Any]|Choice]
    svm:SvmCfg
    svm_grid:dict[str,list[Any]|Choice]
    catalog:str|None=None
    splits:list[Split]=Field(min_length=1)
    cache:str
    output:str
    test:bool

    @model_validator(mode="after")
    def check(self):
        if len({s.id for s in self.splits})!=len(self.splits):
            raise ValueError("split IDs must be unique")
        if self.source=="quantum" and (self.quantum is None or any(s.matrices is not None for s in self.splits)):
            raise ValueError("quantum runs require a quantum config and null matrix paths")
        if self.source=="precomputed" and (self.quantum is not None or self.quantum_grid or any(s.matrices is None for s in self.splits)):
            raise ValueError("precomputed runs require matrix paths, null quantum config and an empty quantum grid")
        return self

def plan(cfg,root):
    choices=None if cfg.catalog is None else catalog(root/cfg.catalog)
    grids={name:resolve(getattr(cfg,f"{name}_grid"),choices,name) for name in ("quantum","svm")}
    if cfg.source=="quantum":
        from quantum import load
        configs=list(sweep(load(root/cfg.quantum),grids["quantum"]))
        configs=[c.model_copy(update={"backend":c.backend.resolve(root)}) for c in configs]
    else:
        configs=[None]
    return configs,list(sweep(cfg.svm,grids["svm"])),grids

def code():
    root=Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)).replace("\\","/"):sha256(p.read_bytes()).hexdigest() for folder in ("quantum","classical","utils","experiments") for p in sorted((root/folder).glob("*.py"))}

def ids(data,part,n):
    out=data[f"row_id_{part}"]
    if out.shape!=(n,) or len(set(out.astype(str)))!=n:
        raise ValueError(f"{part} IDs must be a unique vector matching the sample count")
    return out

def disjoint(*parts):
    seen=set()
    for part in parts:
        values=set(part.astype(str))
        if seen.intersection(values):
            raise ValueError("training, validation and test IDs must be disjoint within each split")
        seen.update(values)

def diagnostics(k):
    d=np.diag(k)
    return {"shape":list(k.shape),"bytes":k.nbytes,"min":float(k.min()),"max":float(k.max()),"diag_min":float(d.min()),"diag_mean":float(d.mean()),"diag_max":float(d.max()),"symmetry_error":float(np.abs(k-k.T).max()),"sym_min_eigenvalue":float(np.linalg.eigvalsh((k+k.T)/2).min())}

def inputs(split,cfg,root,log):
    with np.load(root/split.data,allow_pickle=False) as file:
        features=file["feature_names"]
        if features.ndim!=1 or not len(features) or len(set(features.astype(str)))!=len(features):
            raise ValueError("features must be a nonempty vector of unique feature names")
        if cfg.source=="quantum":
            train=array(file["X_train"])
            val=array(file["X_val"])
            if train.shape[1]!=len(features) or val.shape[1]!=len(features):
                raise ValueError("feature names must match the input columns")
        else:
            train=array(np.load(root/split.matrices.train,allow_pickle=False))
            val=array(np.load(root/split.matrices.val,allow_pickle=False))
            if train.shape[0]!=train.shape[1] or val.shape[1]!=len(train):
                raise ValueError("precomputed train/validation shapes do not match")
        train_ids=ids(file,"train",len(train))
        val_ids=ids(file,"val",len(val))
        disjoint(train_ids,val_ids)
        y=labels(file["y_val"],len(val))
    log.record("data_read",{"split":split.id,"part":"train_val"})
    return {"train":train,"val":val,"train_ids":train_ids,"val_ids":val_ids,"features":features},y

def pair(split,cfg,qcfg,root,cache,log,stamp):
    start=perf_counter()
    data,y=inputs(split,cfg,root,log)
    meta={"source":cfg.source,"split":split.id,"config":None if qcfg is None else qcfg.model_dump(mode="json"),"versions":versions(),"code":{k:v for k,v in stamp.items() if k.startswith("quantum/") or k=="utils/cache.py"}}
    name=key(meta,data)
    hit=cache.get(name)
    if hit is not None:
        arrays,origin=hit
    else:
        origin={"identity":meta}
        if qcfg is None:
            arrays={"train":data["train"],"val":data["val"]}
        else:
            from quantum import Kernel
            kernel=Kernel(qcfg)
            arrays={"train":kernel.fit_transform(data["train"])}
            origin["train"]=kernel.stats.copy()
            log.record("kernel",{"split":split.id,"key":name,"part":"train",**kernel.stats})
            arrays["val"]=kernel.transform(data["val"])
            origin["val"]=kernel.stats.copy()
            log.record("kernel",{"split":split.id,"key":name,"part":"val",**kernel.stats})
            if kernel.ref is not None:
                arrays["ref"]=kernel.ref.copy()
        origin["diagnostics"]=diagnostics(arrays["train"])
        arrays.update(train_ids=data["train_ids"],val_ids=data["val_ids"],features=data["features"])
        cache.put(name,arrays,origin)
    log.record("kernel_pair",{"key":name,"split":split.id,"cached":hit is not None,"seconds":perf_counter()-start,"matrix_bytes":arrays["train"].nbytes+arrays["val"].nbytes,"diagnostics":origin["diagnostics"]})
    return name,arrays,origin,data,y

def test_matrix(split,cfg,qcfg,root,cache,log,name,arrays,data):
    start=perf_counter()
    with np.load(root/split.data,allow_pickle=False) as file:
        if qcfg is None:
            if split.matrices.test is None:
                raise ValueError("test evaluation requires a test matrix path")
            x=array(np.load(root/split.matrices.test,allow_pickle=False))
            if x.shape[1]!=len(arrays["train"]):
                raise ValueError("test kernel columns must match training sample count")
        else:
            x=array(file["X_test"])
            if x.shape[1]!=qcfg.n_features:
                raise ValueError("test feature count does not match the quantum config")
        test_ids=ids(file,"test",len(x))
        disjoint(data["train_ids"],data["val_ids"],test_ids)
        y=labels(file["y_test"],len(x))
    log.record("data_read",{"split":split.id,"part":"test"})
    test_key=key({"reference":name,"part":"test"},{"x":x,"ids":test_ids})
    hit=cache.get(test_key)
    if hit is None:
        origin={"reference":name,"split":split.id}
        if qcfg is None:
            matrix=x
        else:
            from quantum import Kernel
            kernel=Kernel(qcfg).fit(data["train"])
            if "ref" in arrays:
                kernel.ref=arrays["ref"]
            matrix=kernel.transform(x)
            origin["test"]=kernel.stats.copy()
            log.record("kernel",{"split":split.id,"key":test_key,"part":"test",**kernel.stats})
        cache.put(test_key,{"test":matrix,"test_ids":test_ids},origin)
    else:
        stored,origin=hit
        matrix=stored["test"]
    log.record("kernel_test",{"key":test_key,"reference":name,"split":split.id,"cached":hit is not None,"seconds":perf_counter()-start,"matrix_bytes":matrix.nbytes})
    return matrix,y,test_ids,test_key

def execute(cfg,root,cache,log,stamp):
    qcfgs,params,grids=plan(cfg,root)
    log.write("grids.json",grids)
    groups={}
    rows=[]
    features=None
    for qi,qcfg in enumerate(qcfgs):
        log.write(f"configs/kernel-{qi}.json",None if qcfg is None else qcfg.model_dump(mode="json"))
        for di,split in enumerate(cfg.splits):
            name,arrays,origin,data,y=pair(split,cfg,qcfg,root,cache,log,stamp)
            if features is None:
                features=data["features"]
            elif not np.array_equal(features,data["features"]):
                raise ValueError("feature ordering must match across splits")
            for si,param in enumerate(params):
                trial=f"{qi}-{si}"
                svm=SVM(param).fit(arrays["train"])
                fit=svm.stats.copy()
                scores=svm.score(arrays["val"])
                score=svm.stats.copy()
                value=ap(y,scores)
                path=log.arrays(f"scores/{trial}-{di}-val.npz",ids=data["val_ids"],labels=y,scores=scores)
                row={"trial":trial,"kernel":qi,"svm":si,"split":split.id,"kernel_key":name,**param.model_dump(),"val_ap":value,"val_pr_auc":pr_auc(y,scores),"fit_status":fit["fit_status"],"n_support":fit["n_support"],"iterations":fit["iterations"],"warnings":fit["warnings"],"fit_seconds":fit["seconds"],"score_seconds":score["seconds"],"scores":str(path.relative_to(log.path))}
                groups.setdefault((qi,si),[]).append(row)
                rows.append(row)
                log.record("validation",row)
                log.table("trials.csv",rows)
    candidates=[]
    for (qi,si),group in groups.items():
        candidates.append({"kernel":qi,"svm":si,"mean_val_ap":float(np.mean([r["val_ap"] for r in group])),"mean_val_pr_auc":float(np.mean([r["val_pr_auc"] for r in group])),"converged":all(r["fit_status"]==0 for r in group)})
    log.write("candidates.json",candidates)
    valid=[c for c in candidates if c["converged"]]
    if not valid:
        raise RuntimeError("no candidate converged on every split")
    best=max(valid,key=lambda c:c["mean_val_ap"])
    qcfg=qcfgs[best["kernel"]]
    param=params[best["svm"]]
    selection={**best,"quantum":None if qcfg is None else qcfg.model_dump(mode="json"),"params":param.model_dump(),"rule":"maximum mean validation AP across splits; first grid candidate wins ties"}
    log.write("selection.json",selection)
    log.record("selection",selection)
    selected_rows={r["split"]:r for r in groups[(best["kernel"],best["svm"])]}
    final=[]
    for di,split in enumerate(cfg.splits):
        name,arrays,origin,data,y=pair(split,cfg,qcfg,root,cache,log,stamp)
        svm=SVM(param).fit(arrays["train"])
        fit=svm.stats.copy()
        if fit["fit_status"]!=0:
            raise RuntimeError("selected SVM failed to converge during refit")
        model_path=log.path/f"model-{di}.joblib"
        svm.save(model_path)
        log.arrays(f"reference-{di}.npz",train_ids=data["train_ids"],features=data["features"])
        validation=selected_rows[split.id]
        row={"split":split.id,"kernel_key":name,"model":model_path.name,**param.model_dump(),"val_ap":validation["val_ap"],"val_pr_auc":validation["val_pr_auc"],"refit_seconds":fit["seconds"],"n_support":fit["n_support"],"iterations":fit["iterations"]}
        if cfg.test:
            matrix,y,test_ids,test_key=test_matrix(split,cfg,qcfg,root,cache,log,name,arrays,data)
            scores=svm.score(matrix)
            path=log.arrays(f"scores/selected-{di}-test.npz",ids=test_ids,labels=y,scores=scores)
            row.update(test_ap=ap(y,scores),test_pr_auc=pr_auc(y,scores),test_kernel_key=test_key,score_seconds=svm.stats["seconds"],scores=str(path.relative_to(log.path)))
            log.record("test",row)
        final.append(row)
    summary={"selection":selection,"splits":final,"cache":str(cache.path.resolve()),"mean_test_ap":float(np.mean([r["test_ap"] for r in final])) if cfg.test else None,"mean_test_pr_auc":float(np.mean([r["test_pr_auc"] for r in final])) if cfg.test else None}
    log.table("results.csv",final)
    return summary

def run(path):
    path=Path(path).resolve()
    cfg=Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    root=path.parent
    log=Log.create(root/cfg.output)
    stamp=code()
    log.write("config.json",{"path":str(path),"config":cfg.model_dump(mode="json"),"versions":versions(),"code":stamp})
    start=perf_counter()
    try:
        summary=execute(cfg,root,Cache(root/cfg.cache),log,stamp)
    except Exception as err:
        log.record("experiment",{"status":"error","error":f"{type(err).__name__}: {err}","seconds":perf_counter()-start})
        raise
    summary["seconds"]=perf_counter()-start
    log.write("summary.json",summary)
    log.record("experiment",{"status":"ok","seconds":summary["seconds"]})
    return log.path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    args=parser.parse_args()
    path=run(args.config)
    print(f"Results: {path}")
    print((path/"summary.json").read_text(encoding="utf-8"))

if __name__=="__main__":
    main()
