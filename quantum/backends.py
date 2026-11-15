from collections import Counter
from itertools import islice
from time import perf_counter
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Pauli,Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error

def chunks(items,size):
    items=iter(items)
    while batch:=list(islice(items,size)):
        yield batch

class Backend:
    def __init__(self,cfg):
        self.cfg=cfg.resolve()
        cfg=self.cfg
        self.sim=None
        if cfg.kind=="aer":
            noise=NoiseModel.from_dict(cfg.noise_model) if cfg.noise=="backend-derived" else NoiseModel()
            if cfg.noise!="backend-derived":
                for rule in cfg.noise:
                    noise.add_all_qubit_quantum_error(depolarizing_error(rule.prob,rule.qubits),rule.gates)
            self.sim=AerSimulator(method=cfg.method,max_memory_mb=cfg.max_memory_mb,noise_model=noise,**cfg.options)
        self.reset()

    def reset(self):
        self.stats={"circuits":0,"jobs":0,"depth":0,"gates":{},"shots":0,"compile_seconds":0.0,"simulate_seconds":0.0}

    def guard(self,circuits):
        cfg=self.cfg
        if cfg.kind!="statevector" and cfg.method in ("matrix_product_state","tensor_network"):
            return
        n=max(q.num_qubits for q in circuits)
        power=2*n if cfg.method=="density_matrix" else n
        dtype=np.complex64 if cfg.options.get("precision")=="single" else np.complex128
        count=1 if self.sim is None else len(circuits)
        size=(1<<power)*np.dtype(dtype).itemsize*count
        if size>cfg.max_memory_mb*(1<<20):
            raise MemoryError(f"dense states need at least {size/(1<<20):.1f} MiB for this batch; budget is {cfg.max_memory_mb} MiB")

    def compile(self,circuits):
        start=perf_counter()
        self.guard(circuits)
        qs=transpile(circuits,backend=self.sim,optimization_level=self.cfg.optimize,seed_transpiler=self.cfg.seed)
        ops=Counter(self.stats["gates"])
        for q in qs:
            self.stats["depth"]=max(self.stats["depth"],q.depth())
            ops.update(q.count_ops())
        self.stats["gates"]=dict(ops)
        self.stats["circuits"]+=len(qs)
        self.stats["compile_seconds"]+=perf_counter()-start
        return qs

    def run(self,circuits):
        qs=self.compile(circuits)
        seed=None if self.cfg.seed is None else self.cfg.seed+self.stats["jobs"]
        self.stats["jobs"]+=1
        start=perf_counter()
        result=self.sim.run(qs,shots=self.cfg.shots,seed_simulator=seed).result()
        self.stats["simulate_seconds"]+=perf_counter()-start
        self.stats["shots"]+=len(qs)*(self.cfg.shots or 0)
        if not result.success:
            raise RuntimeError(result.status)
        return result

    def prob(self,circuits):
        out=[]
        for batch in chunks(circuits,self.cfg.batch):
            if self.sim is None:
                qs=self.compile(batch)
                start=perf_counter()
                out.extend(abs(Statevector.from_instruction(q).data[0])**2 for q in qs)
                self.stats["simulate_seconds"]+=perf_counter()-start
                continue
            qs=[]
            for q in batch:
                q=q.copy()
                if self.cfg.mode=="exact":
                    if self.cfg.method=="tensor_network":
                        q.save_amplitudes([0],label="p")
                    else:
                        q.save_amplitudes_squared([0],label="p")
                else:
                    q.measure_all()
                qs.append(q)
            result=self.run(qs)
            for i,q in enumerate(qs):
                if self.cfg.mode=="exact":
                    val=result.data(i)["p"][0]
                    out.append(float(abs(val)**2 if self.cfg.method=="tensor_network" else val))
                else:
                    counts=result.get_counts(i)
                    out.append(counts.get("0"*q.num_qubits,0)/sum(counts.values()))
        return np.asarray(out,dtype=float)

    def project(self,circuits,observables):
        obs=[Pauli(p) for p in observables]
        if self.sim is None:
            rows=[]
            for batch in chunks(circuits,self.cfg.batch):
                qs=self.compile(batch)
                start=perf_counter()
                for q in qs:
                    state=Statevector.from_instruction(q)
                    rows.append([float(state.expectation_value(p).real) for p in obs])
                self.stats["simulate_seconds"]+=perf_counter()-start
            return np.asarray(rows)
        if self.cfg.mode=="exact":
            rows=[]
            for batch in chunks(circuits,self.cfg.batch):
                qs=[]
                for q in batch:
                    q=q.copy()
                    for j,p in enumerate(obs):
                        q.save_expectation_value(p,range(q.num_qubits),label=str(j))
                    qs.append(q)
                result=self.run(qs)
                rows.extend([[float(np.real(result.data(i)[str(j)])) for j in range(len(obs))] for i in range(len(qs))])
            return np.asarray(rows)
        vals=[]
        for batch in chunks(self.measure(circuits,observables),self.cfg.batch):
            result=self.run([q for q,mask in batch])
            for i,(q,mask) in enumerate(batch):
                counts=result.get_counts(i)
                vals.append(sum((-1)**((int(bits,2)&mask).bit_count())*count for bits,count in counts.items())/sum(counts.values()))
        return np.asarray(vals).reshape(-1,len(obs))

    def measure(self,circuits,observables):
        for qc in circuits:
            for p in observables:
                q=qc.copy()
                mask=0
                for i,axis in enumerate(reversed(p)):
                    if axis!="I":
                        mask|=1<<i
                    if axis=="X":
                        q.h(i)
                    elif axis=="Y":
                        q.sdg(i)
                        q.h(i)
                q.measure_all()
                yield q,mask
