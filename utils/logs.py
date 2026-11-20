from datetime import datetime,timezone
from importlib.metadata import PackageNotFoundError,version
from pathlib import Path
from threading import Event,Lock,Thread
from time import perf_counter
import csv
import json
import math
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
    def __init__(self,path,interval=120.0):
        if not math.isfinite(interval) or interval<=0:
            raise ValueError("log interval must be a finite positive number of seconds")
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=True)
        self.interval=interval
        self.lock=Lock()

    @classmethod
    def create(cls,root,interval=120.0):
        name=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex
        return cls(Path(root)/name,interval)

    def write(self,name,data):
        path=self.path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
        return path

    def record(self,event,data,message=None):
        row={"time":datetime.now(timezone.utc).isoformat(),"event":event,**data}
        with self.lock:
            with (self.path/"events.jsonl").open("a",encoding="utf-8") as file:
                file.write(json.dumps(row,allow_nan=False)+"\n")
            if message is not None:
                print(f"{row['time'][11:19]} UTC | {message}",flush=True)

    def stage(self,label,event="stage",**data):
        return Progress(self,label,event,data)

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

class Progress:
    """One timed reporter per active stage; batch callbacks only update its snapshot."""
    def __init__(self,log,label,event,data):
        self.log=log
        self.label=label
        self.event=event
        self.data=data
        self.latest={}
        self.reported=0
        self.lock=Lock()
        self.stop=Event()
        self.thread=Thread(target=self.heartbeat,name="experiment-heartbeat",daemon=True)

    def __enter__(self):
        self.start=perf_counter()
        self.emit("started")
        self.thread.start()
        return self

    def __call__(self,data):
        with self.lock:
            self.latest=data.copy()

    def emit(self,status):
        with self.lock:
            data={**self.data,**self.latest,"stage":self.label,"status":status,"seconds":perf_counter()-self.start}
        message=f"{self.label} | {status}"
        if "completed_entries" in data:
            completed=data["completed_entries"]
            message+=f" | {completed:,}/{data['total_entries']:,} ({data['percent']:.1f}%)"
            if status=="running" and completed==self.reported:
                message+=" | batch still running"
            self.reported=completed
        elif status=="running":
            message+=" | still running"
        message+=f" | elapsed={data['seconds']:.0f}s"
        self.log.record(self.event,data,message)

    def heartbeat(self):
        while not self.stop.wait(self.log.interval):
            self.emit("running")

    def __exit__(self,kind,error,tb):
        self.stop.set()
        self.thread.join()
        status="completed" if kind is None else "interrupted" if issubclass(kind,KeyboardInterrupt) else "error"
        self.emit(status)
