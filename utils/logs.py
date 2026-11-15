from datetime import datetime,timezone
from importlib.metadata import PackageNotFoundError,version
from pathlib import Path
import csv
import json
import platform
import uuid
import numpy as np

def versions():
    data={"python":platform.python_version()}
    for name in ("numpy","scikit-learn","qiskit","qiskit-aer"):
        try:
            data[name]=version(name)
        except PackageNotFoundError:
            data[name]=None
    return data

class Log:
    def __init__(self,path):
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=True)

    @classmethod
    def create(cls,root):
        name=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex
        return cls(Path(root)/name)

    def write(self,name,data):
        path=self.path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
        return path

    def record(self,event,data):
        row={"time":datetime.now(timezone.utc).isoformat(),"event":event,**data}
        with (self.path/"events.jsonl").open("a",encoding="utf-8") as file:
            file.write(json.dumps(row,allow_nan=False)+"\n")

    def table(self,name,rows):
        rows=list(rows)
        if not rows:
            return
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (self.path/name).open("w",newline="",encoding="utf-8") as file:
            writer=csv.DictWriter(file,fieldnames=keys)
            writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)

    def arrays(self,name,**arrays):
        path=self.path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**arrays)
        return path
