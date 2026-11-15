from time import perf_counter
import warnings
import joblib
import numpy as np
from pydantic import BaseModel,ConfigDict,Field,PositiveFloat
from sklearn.metrics import auc,average_precision_score,precision_recall_curve
from sklearn.svm import OneClassSVM
from utils.config import sweep

class Config(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True,allow_inf_nan=False)
    nu:float=Field(gt=0,le=1)
    tol:PositiveFloat
    max_iter:int=Field(ge=-1)
    shrinking:bool
    cache_size:PositiveFloat

def array(k):
    k=np.asarray(k)
    if np.iscomplexobj(k):
        raise ValueError("kernel matrices must be real")
    k=np.asarray(k,dtype=float)
    if k.ndim!=2 or not all(k.shape) or not np.isfinite(k).all():
        raise ValueError("kernel matrices must be nonempty, finite and two-dimensional")
    return k

def labels(y,n):
    y=np.asarray(y)
    if y.shape!=(n,) or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2:
        raise ValueError("labels must be a vector containing both 0 and 1, with fraud as 1")
    return y

def ap(y,scores):
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("scores must be a nonempty finite vector")
    return float(average_precision_score(labels(y,len(scores)),scores))

def pr_auc(y,scores):
    """Trapezoidal precision-recall area, with fraud (1) as positive."""
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("scores must be a nonempty finite vector")
    precision,recall,_=precision_recall_curve(labels(y,len(scores)),scores,pos_label=1)
    return float(auc(recall,precision))

class SVM:
    def __init__(self,cfg):
        self.cfg=Config.model_validate(cfg.model_dump() if isinstance(cfg,Config) else cfg)
        self.model=None
        self.stats={}

    def fit(self,k):
        start=perf_counter()
        k=array(k)
        if k.shape[0]!=k.shape[1]:
            raise ValueError("training kernel must be square")
        self.model=None
        model=OneClassSVM(kernel="precomputed",**self.cfg.model_dump())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(k)
        self.model=model
        self.stats={"seconds":perf_counter()-start,"n_train":len(k),"n_support":int(model.n_support_.sum()),"iterations":int(model.n_iter_),"fit_status":int(model.fit_status_),"warnings":[str(w.message) for w in caught]}
        return self

    def score(self,k):
        start=perf_counter()
        if self.model is None:
            raise RuntimeError("fit the SVM first")
        k=array(k)
        if k.shape[1]!=self.model.shape_fit_[0]:
            raise ValueError("cross-kernel columns must match training sample count")
        scores=-self.model.decision_function(k)
        if not np.isfinite(scores).all():
            raise RuntimeError("SVM produced nonfinite scores")
        self.stats={"seconds":perf_counter()-start,"n_query":len(k)}
        return scores

    def save(self,path):
        if self.model is None:
            raise RuntimeError("fit the SVM first")
        joblib.dump({"config":self.cfg.model_dump(),"model":self.model},path)

    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        svm=cls(data["config"])
        svm.model=data["model"]
        return svm

def search(train,val,y,cfg,grid):
    cfg=Config.model_validate(cfg.model_dump() if isinstance(cfg,Config) else cfg)
    best=None
    rows=[]
    for params in sweep(cfg,grid):
        model=SVM(params).fit(train)
        fit=model.stats.copy()
        scores=model.score(val)
        row={**params.model_dump(),"ap":ap(y,scores),"pr_auc":pr_auc(y,scores),"fit_seconds":fit["seconds"],"score_seconds":model.stats["seconds"],"fit_status":fit["fit_status"],"n_support":fit["n_support"],"iterations":fit["iterations"]}
        rows.append(row)
        if fit["fit_status"]==0 and (best is None or row["ap"]>best[0]):
            best=row["ap"],model
    if best is None:
        raise RuntimeError("no SVM candidate converged")
    return best[1],rows
