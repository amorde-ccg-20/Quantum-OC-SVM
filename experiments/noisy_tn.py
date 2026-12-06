"""Direct density tensor contraction of Qiskit depolarizing channels on GPU."""
import numpy as np
from qiskit import transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SuperOp
from qiskit_aer.noise import depolarizing_error

from quantum.maps import FeatureMap


def channel_tensor(error, n):
    # Qiskit SuperOp uses column-vectorized density matrices. Our wire index
    # packs each qubit's ket/bra pair into a local dimension of four.
    axes = [a for i in range(n) for a in (n+i, i)]
    axes += [a for i in range(n) for a in (3*n+i, 2*n+i)]
    return np.asarray(SuperOp(error).data).reshape((2,)*(4*n)).transpose(axes).reshape(4**n, 4**n)


def unitary_superop(matrix, n):
    if n == 1:
        return np.einsum('ac,bd->abcd', matrix, matrix.conj()).reshape(4,4)
    matrix = matrix.reshape(2,2,2,2)
    return np.einsum('aceg,bdfh->abcdefgh', matrix, matrix.conj()).reshape(16,16)


class NoisyProbability:
    """Compute P(0...0) after a noisy U(y)^dagger U(x) overlap circuit.

    Channels act after every u/cx gate, including gates in the inverse half.
    This is an exact channel average, without shots, trajectory sampling,
    dense density matrices or a noiseless-amplitude substitution.
    """
    def __init__(self, cfg, p1, p2, memory_limit='2GiB'):
        if np.lib.NumpyVersion(np.__version__) >= np.lib.NumpyVersion('2.4.0'):
            raise RuntimeError('Use bash fast-gpu-python.sh for compatible NumPy')
        if not 0 <= p1 <= 1 or not 0 <= p2 <= 1:
            raise ValueError('Depolarizing strengths must be between zero and one')
        import cupy as cp
        from cuquantum import Network
        self.state = None
        self.cp = cp
        self.channels = {1: channel_tensor(depolarizing_error(p1,1),1),
                         2: channel_tensor(depolarizing_error(p2,2),2)}
        fmap = FeatureMap(cfg.map,cfg.n_features,cfg.n_qubits)
        left = list(fmap.params)
        right = list(ParameterVector('y',cfg.n_features))
        overlap = fmap.circuit.compose(fmap.circuit.assign_parameters(dict(zip(left,right))).inverse())
        # Keep the same u/cx decomposition and optimization=0 as the clean
        # direct runner, so optimization cannot remove noisy gate locations.
        self.template = transpile(overlap,basis_gates=['u','cx'],optimization_level=0,
                                  seed_transpiler=cfg.backend.seed)
        self.gate_counts = dict(self.template.count_ops())
        lookup = {p:i for i,p in enumerate(left+right)}
        gates = []
        self.dynamic = []
        for item in self.template.data:
            op = item.operation
            if op.name == 'barrier':
                continue
            if op.name not in ('u','cx'):
                raise ValueError(f'Unsupported noisy gate {op.name}')
            modes = tuple(self.template.find_bit(q).index for q in item.qubits)[::-1]
            if any(getattr(v,'parameters',set()) for v in op.params):
                expressions = [(v,tuple((p,lookup[p]) for p in getattr(v,'parameters',set()))) for v in op.params]
                gates.append((modes,len(self.dynamic),None))
                self.dynamic.append(expressions)
            else:
                n = len(modes)
                tensor = (self.channels[n] @ unitary_superop(np.asarray(op.to_matrix()),n)).reshape((4,)*(2*n))
                gates.append((modes,None,cp.asarray(tensor,order='F')))
        self.host = np.empty((4,4,len(self.dynamic)),dtype=np.complex128,order='F')
        self.fill(np.full(2*cfg.n_features,.123))
        self.device = cp.asarray(self.host,order='F')
        self.operands = []
        zero = cp.asarray([1,0,0,0],dtype=np.complex128)
        labels = list(range(cfg.n_qubits))
        next_label = cfg.n_qubits
        network = []
        for label in labels:
            self.operands.append(zero)
            network.extend((zero,[label]))
        for modes,index,tensor in gates:
            operand = tensor if index is None else self.device[:,:,index]
            incoming = [labels[i] for i in modes]
            outgoing = list(range(next_label,next_label+len(modes)))
            next_label += len(modes)
            for mode,label in zip(modes,outgoing):
                labels[mode] = label
            self.operands.append(operand)
            network.extend((operand,outgoing+incoming))
        for label in labels:
            self.operands.append(zero)
            network.extend((zero,[label]))
        self.state = Network(*network,[],options=dict(device_id=0,memory_limit=memory_limit))
        try:
            self.state.contract_path(optimize=dict(samples=8))
        except BaseException:
            self.close()
            raise

    def fill(self, values):
        for i,expressions in enumerate(self.dynamic):
            theta,phi,lam = [float(v.bind({p:values[j] for p,j in bindings})) if bindings else float(v)
                             for v,bindings in expressions]
            c,s = np.cos(theta/2),np.sin(theta/2)
            matrix = np.asarray([[c,-np.exp(1j*lam)*s],
                                 [np.exp(1j*phi)*s,np.exp(1j*(phi+lam))*c]])
            self.host[:,:,i] = self.channels[1] @ unitary_superop(matrix,1)

    def probability(self, x, y):
        self.fill(np.concatenate((x,y)))
        self.device.set(self.host)
        self.state.reset_operands(*self.operands)
        value = complex(self.state.contract().item())
        if not np.isfinite(value) or abs(value.imag)>1e-9 or not -1e-9<=value.real<=1+1e-9:
            raise RuntimeError(f'Invalid noisy probability: {value}')
        return float(np.clip(value.real,0,1))

    def close(self):
        if self.state is not None:
            self.state.free()
            self.state = None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
