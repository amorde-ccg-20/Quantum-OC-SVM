from hashlib import sha256
from pathlib import Path
import json
import uuid
import numpy as np

def digest(x):
    x=np.ascontiguousarray(x)
    if x.dtype.hasobject:
        raise ValueError("object arrays cannot be cached")
    h=sha256(json.dumps([x.dtype.str,list(x.shape)]).encode())
    h.update(memoryview(x).cast("B"))
    return h.hexdigest()

def key(meta,arrays):
    data={"meta":meta,"arrays":{name:digest(x) for name,x in sorted(arrays.items())}}
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()

class Cache:
    def __init__(self,path):
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=True)

    def get(self,name):
        path=self.path/name
        if not path.with_suffix(".json").exists() or not path.with_suffix(".npz").exists():
            return None
        meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as file:
            arrays={k:file[k] for k in file.files}
        hashes={k:digest(v) for k,v in arrays.items()}
        if hashes!=meta.pop("hashes"):
            raise ValueError(f"cache integrity check failed: {name}")
        return arrays,meta

    def put(self,name,arrays,meta):
        path=self.path/name
        temp=self.path/(name+"-"+uuid.uuid4().hex)
        data={**meta,"hashes":{k:digest(v) for k,v in arrays.items()}}
        try:
            np.savez(temp.with_suffix(".npz"),**arrays)
            temp.with_suffix(".json").write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
            temp.with_suffix(".npz").replace(path.with_suffix(".npz"))
            temp.with_suffix(".json").replace(path.with_suffix(".json"))
        finally:
            temp.with_suffix(".npz").unlink(missing_ok=True)
            temp.with_suffix(".json").unlink(missing_ok=True)
