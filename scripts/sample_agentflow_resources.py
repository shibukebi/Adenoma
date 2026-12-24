"""Read-only GPU2 sampling for the dedicated fixed-test service."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--interval',type=float,default=15.)
    args=p.parse_args()
    while True:
        row=dict(timestamp=datetime.now(timezone.utc).isoformat(),sampler_pid=os.getpid(),gpu_physical_index=2,
                 interpretation='device occupancy and PID snapshots; external processes, if any, are not attributed to AgentFlow')
        for name,command in [('gpu',['nvidia-smi','--id=2','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,utilization.memory','--format=csv,noheader,nounits']),
                             ('processes',['nvidia-smi','--id=2','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])]:
            try:
                r=subprocess.run(command,capture_output=True,text=True,timeout=10)
                row[name]=dict(returncode=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())
            except Exception as exc:row[name]=dict(error=str(exc))
        with args.output.open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        time.sleep(args.interval)


if __name__=='__main__':main()
