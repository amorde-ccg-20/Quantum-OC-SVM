from math import isfinite
from pathlib import Path
from typing import Any,Literal
import json
import yaml
from pydantic import BaseModel,ConfigDict,Field,PositiveFloat,PositiveInt,field_validator,model_validator
from utils.config import sweep as expand

class Model(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True,allow_inf_nan=False)

class ScaleCfg(Model):
    kind:Literal["none","minmax"]
    range:tuple[float,float]
    clip:bool
    bandwidth:PositiveFloat

    @model_validator(mode="after")
    def check(self):
        if self.range[0]>=self.range[1]:
            raise ValueError("scale.range must be increasing")
        if self.kind=="none" and self.clip:
            raise ValueError("clip requires minmax scaling")
        return self

class MapCfg(Model):
    kind:Literal["angle","real-amp","z","zz","pauli"]
    reps:PositiveInt
    entanglement:str|list[tuple[int,int]]
    layout:list[list[int|None]]|None
    options:dict[str,Any]

    @model_validator(mode="after")
    def check(self):
        if isinstance(self.entanglement,str) and self.entanglement not in {"none","linear","reverse_linear","circular","full"}:
            raise ValueError("unsupported entanglement")
        keys={"axes","gate","hadamard"} if self.kind=="angle" else (set() if self.kind=="real-amp" else {"alpha"})
        if self.kind=="pauli":
            keys.add("paulis")
        weight_keys={"feature_weights","interaction_weights"}
        if weight_keys.intersection(self.options):
            if self.kind!="angle" or self.options.get("gate")!="rzz" or not weight_keys.issubset(self.options):
                raise ValueError("both weight vectors require the custom angle map with RZZ interactions")
            keys.update(weight_keys)
            # Shared weights are vectors; independent weights are matrices.
            def valid_vector(values):
                return (isinstance(values,list) and bool(values) and
                        all(type(v) in (int,float) and isfinite(v) and v>0 for v in values))
            def valid_matrix(values):
                return (isinstance(values,list) and len(values)==self.reps and
                        all(valid_vector(row) for row in values))
            f=self.options["feature_weights"]
            e=self.options["interaction_weights"]
            if not ((valid_vector(f) and valid_vector(e)) or
                    (valid_matrix(f) and valid_matrix(e))):
                raise ValueError("both weights must be finite positive vectors or both must be matrices with one row per repetition")
        if set(self.options)!=keys:
            raise ValueError(f"{self.kind} options must contain exactly {sorted(keys)}")
        if self.kind=="angle":
            axes=self.options["axes"]
            if not isinstance(axes,list) or not axes or any(a not in ("x","y","z") for a in axes):
                raise ValueError("axes must be a nonempty list of x, y or z")
            if self.options["gate"] not in ("cx","cz","rzz") or type(self.options["hadamard"]) is not bool:
                raise ValueError("angle requires gate cx/cz/rzz and boolean hadamard")
        elif self.kind!="real-amp":
            alpha=self.options["alpha"]
            if type(alpha) not in (int,float) or not isfinite(alpha) or alpha<=0:
                raise ValueError("alpha must be finite and positive")
        if self.kind=="pauli":
            paulis=self.options["paulis"]
            if not isinstance(paulis,list) or not paulis or any(not isinstance(p,str) or not p or set(p)-set("IXYZ") or set(p)=={"I"} for p in paulis):
                raise ValueError("paulis must contain nonidentity Pauli strings")
        return self

class NoiseCfg(Model):
    gates:list[str]=Field(min_length=1)
    qubits:PositiveInt
    prob:float=Field(ge=0,le=1)

class BackendCfg(Model):
    kind:Literal["statevector","aer"]
    mode:Literal["exact","shots"]
    method:Literal["statevector","density_matrix","matrix_product_state","tensor_network"]|None
    shots:PositiveInt|None
    seed:int|None=Field(ge=0)
    batch:PositiveInt
    optimize:int=Field(ge=0,le=3)
    max_memory_mb:PositiveInt
    noise:list[NoiseCfg]|Literal["backend-derived"]
    noise_model:dict[str,Any]|str|None=None
    options:dict[str,Any]

    @field_validator("mode",mode="before")
    @classmethod
    def mode_name(cls,value):
        return "shots" if value=="sampled" else value

    @field_validator("noise",mode="before")
    @classmethod
    def noise_name(cls,value):
        return [] if value=="none" else value

    @property
    def noisy(self):
        return self.noise=="backend-derived" or any(rule.prob>0 for rule in self.noise)

    def resolve(self,root=Path(".")):
        if not isinstance(self.noise_model,str):
            return self
        data=self.model_dump()
        data["noise_model"]=json.loads((root/self.noise_model).read_text(encoding="utf-8"))
        return type(self).model_validate(data)

    @model_validator(mode="after")
    def check(self):
        if (self.mode=="shots")!=(self.shots is not None):
            raise ValueError("shots must be positive in shots mode and null in exact mode")
        if self.kind=="statevector" and (self.mode!="exact" or self.method is not None or self.noise or self.options):
            raise ValueError("statevector requires exact mode, null method and no noise/options")
        if self.kind=="aer" and self.method is None:
            raise ValueError("aer requires a method")
        if self.noise and self.mode=="exact" and self.method!="density_matrix":
            raise ValueError("exact noisy simulation requires density_matrix")
        if self.noise=="backend-derived":
            if self.noise_model is None or (isinstance(self.noise_model,dict) and not isinstance(self.noise_model.get("errors"),list)):
                raise ValueError("backend-derived noise requires a NoiseModel JSON snapshot or dictionary")
        elif self.noise_model is not None:
            raise ValueError("noise_model is only used with backend-derived noise")
        reserved={"method","shots","seed_simulator","max_memory_mb","noise_model"}
        if reserved.intersection(self.options):
            raise ValueError("backend.options duplicates an explicit backend setting")
        device=self.options.get("device","CPU")
        precision=self.options.get("precision","double")
        if device not in ("CPU","GPU","Thrust") or precision not in ("single","double"):
            raise ValueError("unsupported backend device or precision")
        if self.method=="matrix_product_state" and device!="CPU":
            raise ValueError("matrix_product_state requires CPU")
        if self.method=="tensor_network" and device!="GPU":
            raise ValueError("tensor_network requires GPU and a compatible Aer build")
        if self.method!="matrix_product_state" and any(k.startswith(("matrix_product_state_","mps_")) for k in self.options):
            raise ValueError("MPS options require matrix_product_state")
        return self

class KernelCfg(Model):
    kind:Literal["fidelity","projected"]
    gamma:PositiveFloat|None
    observables:list[str]

    @model_validator(mode="after")
    def check(self):
        if self.kind=="fidelity" and (self.gamma is not None or self.observables):
            raise ValueError("fidelity requires null gamma and empty observables")
        if self.kind=="projected" and (self.gamma is None or not self.observables):
            raise ValueError("projected requires gamma and observables")
        return self

class Config(Model):
    n_features:PositiveInt
    n_qubits:PositiveInt
    scale:ScaleCfg
    map:MapCfg
    backend:BackendCfg
    kernel:KernelCfg

    @model_validator(mode="after")
    def check(self):
        layout=self.map.layout
        if layout is not None:
            if not layout or any(len(row)!=self.n_qubits for row in layout):
                raise ValueError("each layout row must have n_qubits entries")
            ids=[i for row in layout for i in row if i is not None]
            if any(i<0 or i>=self.n_features for i in ids) or set(ids)!=set(range(self.n_features)):
                raise ValueError("layout must use every feature and only valid feature indices")
        if self.map.kind=="zz" and self.n_qubits<2:
            raise ValueError("zz requires at least two qubits")
        if self.map.kind=="pauli" and any(len(p)>self.n_qubits for p in self.map.options["paulis"]):
            raise ValueError("Pauli terms cannot exceed n_qubits")
        if isinstance(self.map.entanglement,list):
            if self.map.kind=="pauli" and any(len(p)>2 for p in self.map.options["paulis"]):
                raise ValueError("custom edges support only one- and two-qubit Pauli terms")
            for a,b in self.map.entanglement:
                if a==b or min(a,b)<0 or max(a,b)>=self.n_qubits:
                    raise ValueError("invalid entanglement edge")
        if "feature_weights" in self.map.options:
            if self.map.entanglement!="linear" or self.map.layout is not None or self.n_features!=self.n_qubits or self.n_qubits<2:
                raise ValueError("weighted RZZ maps currently require linear entanglement and one feature per qubit")
            f=self.map.options["feature_weights"]
            e=self.map.options["interaction_weights"]
            f_rows=f if isinstance(f[0],list) else [f]
            e_rows=e if isinstance(e[0],list) else [e]
            if any(len(row)!=self.n_features for row in f_rows) or any(len(row)!=self.n_qubits-1 for row in e_rows):
                raise ValueError("each weight row must match feature and linear-edge counts")
        for p in self.kernel.observables:
            if len(p)!=self.n_qubits or set(p)-set("IXYZ"):
                raise ValueError("observables must be n_qubits Pauli strings")
        return self

def load(path):
    path=Path(path)
    cfg=Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    return cfg.model_copy(update={"backend":cfg.backend.resolve(path.parent)})

def sweep(cfg,grid):
    if not isinstance(cfg,Config):
        cfg=Config.model_validate(cfg)
    yield from expand(cfg,grid)
