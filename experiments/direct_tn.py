"""Reusable GPU tensor network for exact noiseless fidelity, not a dense state."""
import numpy as np
from qiskit import transpile
from qiskit.circuit import ParameterVector

from quantum.maps import FeatureMap


class DirectFidelity:
    def __init__(self,cfg,precision="double",memory_limit="2GiB"):
        if np.lib.NumpyVersion(np.__version__)>=np.lib.NumpyVersion("2.4.0"):
            raise RuntimeError("Use bash fast-gpu-python.sh; cuQuantum 24.08 requires the isolated NumPy environment")
        import cupy as cp
        from cuquantum import Network

        if precision not in ("double","single"):
            raise ValueError("precision must be double or single")
        self.cp=cp
        self.dtype=np.complex128 if precision=="double" else np.complex64
        self.tolerance=1e-9 if precision=="double" else 1e-4
        self.n=cfg.n_qubits
        self.fmap=FeatureMap(cfg.map,cfg.n_features,cfg.n_qubits)
        left=list(self.fmap.params)
        right=list(ParameterVector("y",cfg.n_features))
        template=self.fmap.circuit.compose(self.fmap.circuit.assign_parameters(dict(zip(left,right))).inverse())
        # Compile topology once. A global phase is irrelevant to squared overlap.
        template=transpile(template,basis_gates=["u","cx"],optimization_level=0,seed_transpiler=cfg.backend.seed)
        params={p:i for i,p in enumerate(left+right)}
        gates=[]
        self.dynamic=[]
        for instruction in template.data:
            op=instruction.operation
            modes=tuple(template.find_bit(q).index for q in instruction.qubits)[::-1]
            if op.name=="barrier":
                continue
            if op.name!="u" and op.name!="cx":
                raise ValueError(f"unsupported compiled instruction: {op.name}")
            varying=any(getattr(v,"parameters",set()) for v in op.params)
            if varying:
                expressions=[]
                for value in op.params:
                    bindings=tuple((p,params[p]) for p in getattr(value,"parameters",set()))
                    expressions.append((value,bindings))
                index=len(self.dynamic)
                self.dynamic.append(expressions)
                gates.append((modes,index,None))
            else:
                tensor=np.asarray(op.to_matrix(),dtype=self.dtype).reshape((2,)*(2*len(modes)))
                gates.append((modes,None,cp.asarray(tensor,order="F")))
        self.host=np.empty((2,2,len(self.dynamic)),dtype=self.dtype,order="F")
        self.fill(np.full(2*cfg.n_features,.123))
        self.device=cp.asarray(self.host,order="F")
        self.state=None
        self.operands=[]
        self.constants=[]
        zero=cp.asarray([1,0],dtype=self.dtype)
        self.constants.append(zero)
        labels=list(range(self.n));next_label=self.n;network=[]
        for i in range(self.n):
            self.operands.append(zero);network.extend((zero,[labels[i]]))
        for modes,index,tensor in gates:
            operand=tensor if index is None else self.device[:,:,index]
            if index is None:
                self.constants.append(tensor)
            incoming=[labels[i] for i in modes]
            outgoing=list(range(next_label,next_label+len(modes)));next_label+=len(modes)
            for mode,label in zip(modes,outgoing):
                labels[mode]=label
            self.operands.append(operand);network.extend((operand,outgoing+incoming))
        # Close every final wire with <0|. The output is one scalar amplitude,
        # never a tensor with 2**n entries. The stable Network API avoids an
        # accessor workspace issue in the 24.08 experimental State interface.
        for i in range(self.n):
            self.operands.append(zero);network.extend((zero,[labels[i]]))
        self.state=Network(*network,[],options={"device_id":0,"memory_limit":memory_limit})
        try:
            self.state.contract_path(optimize={"samples":8})
        except BaseException:
            self.close()
            raise

    def fill(self,values):
        for i,expressions in enumerate(self.dynamic):
            angles=[]
            for value,bindings in expressions:
                angles.append(float(value.bind({p:values[j] for p,j in bindings})) if bindings else float(value))
            theta,phi,lam=angles
            c,s=np.cos(theta/2),np.sin(theta/2)
            self.host[:,:,i]=((c,-np.exp(1j*lam)*s),(np.exp(1j*phi)*s,np.exp(1j*(phi+lam))*c))

    def probability(self,x,y):
        self.fill(np.concatenate((x,y)))
        # One host-to-device transfer, then update existing network operators.
        self.device.set(self.host)
        self.state.reset_operands(*self.operands)
        amplitude=self.state.contract()
        value=float(abs(complex(amplitude.item()))**2)
        if not np.isfinite(value) or value>1+self.tolerance:
            raise RuntimeError(f"invalid fidelity from GPU contraction: {value}")
        return float(np.clip(value,0,1))

    def close(self):
        if getattr(self,"state",None) is not None:
            self.state.free()
            self.state=None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
