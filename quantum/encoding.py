import numpy as np

class Encoder:
    def __init__(self,cfg,n_features):
        self.cfg=cfg
        self.n_features=n_features
        self.lo=None
        self.span=None

    def array(self,x):
        x=np.asarray(x)
        if np.iscomplexobj(x):
            raise ValueError("features must be real")
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.n_features or not len(x):
            raise ValueError(f"expected a nonempty (n, {self.n_features}) array")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        return x

    def fit(self,x):
        x=self.array(x)
        self.lo=x.min(axis=0)
        span=x.max(axis=0)-self.lo
        self.span=np.where(span==0,1,span)
        return self

    def transform(self,x):
        x=self.array(x)
        if self.cfg.kind=="minmax":
            if self.lo is None:
                raise RuntimeError("fit the encoder on training data first")
            a,b=self.cfg.range
            x=(x-self.lo)/self.span
            if self.cfg.clip:
                x=np.clip(x,0,1)
            x=a+(b-a)*x
        x=x*self.cfg.bandwidth
        if not np.isfinite(x).all():
            raise ValueError("encoding overflowed")
        return x

    def state(self):
        return {"lo":None if self.lo is None else self.lo.tolist(),"span":None if self.span is None else self.span.tolist()}

    def restore(self,state):
        lo,span=state["lo"],state["span"]
        if lo is None and span is None:
            self.lo=self.span=None
            return self
        lo=self.array([lo])[0]
        span=self.array([span])[0]
        if np.any(span<=0):
            raise ValueError("encoding span must be positive")
        self.lo,self.span=lo.copy(),span.copy()
        return self
