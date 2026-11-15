from time import perf_counter
import numpy as np
from .backends import Backend,chunks
from .config import Config
from .encoding import Encoder
from .maps import FeatureMap

class Kernel:
    def __init__(self,cfg):
        self.cfg=Config.model_validate(cfg.model_dump() if isinstance(cfg,Config) else cfg)
        self.cfg=self.cfg.model_copy(update={"backend":self.cfg.backend.resolve()})
        self.encoder=Encoder(self.cfg.scale,self.cfg.n_features)
        self.map=FeatureMap(self.cfg.map,self.cfg.n_features,self.cfg.n_qubits)
        self.backend=Backend(self.cfg.backend)
        self.train=None
        self.ref=None
        self.stats={}

    def fit(self,x):
        self.train=None
        self.ref=None
        self.encoder.fit(x)
        self.train=self.encoder.transform(x).copy()
        return self

    def fit_transform(self,x):
        self.fit(x)
        return self.transform(x)

    def transform(self,x):
        if self.train is None:
            raise RuntimeError("fit the kernel on training data first")
        return self.compute(self.encoder.transform(x),self.train,True)

    def evaluate(self,x,y=None):
        x=self.encoder.transform(x)
        y=x if y is None else self.encoder.transform(y)
        return self.compute(x,y,False)

    def __call__(self,x,y=None):
        return self.evaluate(x,y)

    def compute(self,x,y,ref):
        start=perf_counter()
        self.backend.reset()
        same=np.array_equal(x,y)
        if self.cfg.kernel.kind=="fidelity":
            matrix=self.fidelity(x,y,same)
        else:
            if ref and self.ref is None:
                self.ref=self.project(y)
            b=self.ref if ref else self.project(y)
            a=b if same else self.project(x)
            matrix=np.empty((len(x),len(y)))
            for rows in chunks(range(len(x)),self.cfg.backend.batch):
                d=a[rows,None,:]-b[None,:,:]
                matrix[rows]=np.exp(-self.cfg.kernel.gamma*np.einsum("ijk,ijk->ij",d,d))
        if not np.isfinite(matrix).all():
            raise RuntimeError("kernel contains nonfinite entries")
        self.stats={**self.backend.stats,"seconds":perf_counter()-start,"shape":list(matrix.shape),"config":self.cfg.model_dump(mode="json"),"encoding":self.encoder.state(),"map_depth":self.map.circuit.depth(),"map_gates":dict(self.map.circuit.count_ops())}
        return matrix

    def fidelity(self,x,y,same):
        ideal=not self.cfg.backend.noisy
        matrix=np.empty((len(x),len(y)))
        if same and ideal:
            np.fill_diagonal(matrix,1)
            pairs=((i,j) for i in range(len(x)) for j in range(i+1,len(y)))
        else:
            pairs=((i,j) for i in range(len(x)) for j in range(len(y)))
        for batch in chunks(pairs,self.cfg.backend.batch):
            circuits=(self.map.bind(x[i]).compose(self.map.bind(y[j]).inverse()) for i,j in batch)
            vals=self.backend.prob(circuits)
            for (i,j),val in zip(batch,vals):
                matrix[i,j]=val
                if same and ideal:
                    matrix[j,i]=val
        return np.clip(matrix,0,1)

    def project(self,x):
        return self.backend.project((self.map.bind(row) for row in x),self.cfg.kernel.observables)
