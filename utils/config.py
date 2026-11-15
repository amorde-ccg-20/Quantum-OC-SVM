from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel,ConfigDict,Field

class Choice(BaseModel):
    model_config=ConfigDict(extra="forbid")
    select:list[Any]=Field(min_length=1)

def catalog(path):
    data=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data,dict) or set(data)!={"quantum","svm"}:
        raise ValueError("catalog must contain quantum and svm sections")
    for section,grid in data.items():
        if not isinstance(grid,dict) or any(not isinstance(k,str) or not isinstance(v,list) or not v for k,v in grid.items()):
            raise ValueError(f"catalog {section} entries must be named nonempty lists")
    return data

def equal(a,b):
    if isinstance(a,bool) or isinstance(b,bool):
        return type(a) is type(b) and a==b
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def resolve(grid,choices=None,section=None):
    out={}
    for name,entry in grid.items():
        if isinstance(entry,list):
            if not entry:
                raise ValueError(f"{name} candidates cannot be empty")
            out[name]=deepcopy(entry)
            continue
        ref=entry if isinstance(entry,Choice) else Choice.model_validate(entry)
        if choices is None or section not in choices or name not in choices[section]:
            raise ValueError(f"catalog entry not found: {section}.{name}")
        if any(not any(equal(v,c) for c in choices[section][name]) for v in ref.select):
            raise ValueError(f"selection is outside the catalog: {section}.{name}")
        out[name]=deepcopy(ref.select)
    return out

def sweep(cfg,grid):
    if any(not isinstance(v,list) or not v for v in grid.values()):
        raise ValueError("each grid entry must be a nonempty list")
    for vals in product(*grid.values()):
        data=deepcopy(cfg.model_dump())
        for key,val in sorted(zip(grid,vals),key=lambda item:item[0].count(".")):
            node=data
            parts=key.split(".")
            for part in parts[:-1]:
                if not isinstance(node,dict) or part not in node:
                    raise ValueError(f"unknown config path: {key}")
                node=node[part]
            option=len(parts)>2 and parts[-2]=="options"
            if not isinstance(node,dict) or (parts[-1] not in node and not option):
                raise ValueError(f"unknown config path: {key}")
            node[parts[-1]]=val
        yield type(cfg).model_validate(data)
