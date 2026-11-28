from itertools import combinations
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import pauli_feature_map,real_amplitudes,z_feature_map,zz_feature_map

class FeatureMap:
    def __init__(self,cfg,n_features,n_qubits):
        self.cfg=cfg
        self.n_features=n_features
        self.n_qubits=n_qubits
        self.params=ParameterVector("x",n_features)
        self.layout=cfg.layout
        if self.layout is None:
            self.layout=[[i if i<n_features else None for i in range(j,j+n_qubits)] for j in range(0,n_features,n_qubits)]
        self.circuit=self.build()
        if set(self.circuit.parameters)!=set(self.params):
            raise ValueError("the feature map must depend on every input feature")

    def edges(self):
        ent=self.cfg.entanglement
        n=self.n_qubits
        if isinstance(ent,list):
            return ent
        if ent=="none":
            return []
        if ent=="full":
            return list(combinations(range(n),2))
        edges=[(i,i+1) for i in range(n-1)]
        if ent=="reverse_linear":
            return edges[::-1]
        if ent=="circular" and n>2:
            edges.append((n-1,0))
        return edges

    def build_real_amp(self):
        qc=QuantumCircuit(self.n_qubits)
        base=real_amplitudes(self.n_qubits,reps=self.cfg.reps,entanglement=self.edges(),parameter_prefix="d")
        parameters=list(base.parameters)
        for row in self.layout:
            values=[0 if i is None else self.params[i] for i in row]
            # Data reupload binds each RY layer, including the final one, to the same input row.
            qc.compose(base.assign_parameters(dict(zip(parameters,values*(self.cfg.reps+1)))),inplace=True)
        return qc

    def build(self):
        cfg=self.cfg
        if cfg.kind=="real-amp":
            return self.build_real_amp()
        qc=QuantumCircuit(self.n_qubits)
        if cfg.kind!="angle":
            fn={"z":z_feature_map,"zz":zz_feature_map,"pauli":pauli_feature_map}[cfg.kind]
            ent=cfg.entanglement
            if ent=="none" or isinstance(ent,list):
                terms=cfg.options["paulis"] if cfg.kind=="pauli" else (["Z"] if cfg.kind=="z" else ["Z","ZZ"])
                ent={len(p):([] if cfg.entanglement=="none" else cfg.entanglement) for p in terms}
                if any(len(p)==1 for p in terms):
                    ent[1]=[(i,) for i in range(self.n_qubits)]
            base=fn(self.n_qubits,reps=1,entanglement=ent,parameter_prefix="p",**cfg.options)
            params=list(base.parameters)
            if len(params)!=self.n_qubits:
                raise ValueError("this Pauli map does not encode every qubit parameter")
        for rep in range(cfg.reps):
            feature_weights=cfg.options.get("feature_weights")
            interaction_weights=cfg.options.get("interaction_weights")
            if feature_weights is not None and isinstance(feature_weights[0],list):
                feature_weights=feature_weights[rep]
                interaction_weights=interaction_weights[rep]
            for row in self.layout:
                vals=[0 if i is None else self.params[i] for i in row]
                if cfg.kind!="angle":
                    qc.compose(base.assign_parameters(dict(zip(params,vals))),inplace=True)
                    continue
                for q,i in enumerate(row):
                    if cfg.options["hadamard"]:
                        qc.h(q)
                    if i is not None:
                        for axis in cfg.options["axes"]:
                            weights=feature_weights
                            angle=vals[q] if weights is None or weights[i]==1.0 else weights[i]*vals[q]
                            getattr(qc,f"r{axis}")(angle,q)
                for edge_index,(a,b) in enumerate(self.edges()):
                    if cfg.options["gate"]=="rzz":
                        weights=interaction_weights
                        angle=vals[a]*vals[b]
                        if weights is not None and weights[edge_index]!=1.0:
                            angle=weights[edge_index]*angle
                        qc.rzz(angle,a,b)
                    else:
                        getattr(qc,cfg.options["gate"])(a,b)
        return qc

    def bind(self,x):
        if len(x)!=self.n_features:
            raise ValueError("feature count does not match the map")
        return self.circuit.assign_parameters(dict(zip(self.params,x)))
