#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import subprocess


def command(*args: str) -> str:
    return subprocess.run(args, check=False, capture_output=True, text=True, timeout=10).stdout


def detect() -> dict:
    gpus = []
    if shutil.which("nvidia-smi"):
        output = command("nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version,pci.bus_id", "--format=csv,noheader,nounits")
        for row in csv.reader(output.splitlines()):
            if len(row) == 6:
                gpus.append({"index": int(row[0]), "model": row[1].strip(), "vram_mib": float(row[2]), "free_vram_mib": float(row[3]), "driver_version": row[4].strip(), "pci_bus_id": row[5].strip()})
    return {"schema_version": "1.0", "gpus": gpus, "lscpu": json.loads(command("lscpu", "-J") or "{}"),
            "memory": command("free", "-b"), "disk": command("df", "-B1", "--output=source,size,avail,target")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect non-sensitive hardware facts for ModelFit")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.output, "w") as stream:
        json.dump(detect(), stream, ensure_ascii=False, indent=2)
