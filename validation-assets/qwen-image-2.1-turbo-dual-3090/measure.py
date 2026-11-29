import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image
import psutil
import pynvml


def measure(model, output_dir, handles):
    output_dir.mkdir()
    output = output_dir / "t2i.png"
    command = [
        sys.executable, "-u", "examples/offline_inference/text_to_image/text_to_image.py",
        "--model", str(model), "--prompt", "A ceramic teapot on a wooden table",
        "--height", "1024", "--width", "1024", "--seed", "42",
        "--cfg-scale", "1.0", "--guidance-scale", "1.0", "--enforce-eager",
        "--enable-cpu-offload", "--tensor-parallel-size", "1", "--ulysses-degree", "2",
        "--output", str(output),
    ]
    for handle in handles:
        if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            raise RuntimeError("Selected GPU already has a compute process")
    environment = os.environ.copy()
    environment["HF_HUB_OFFLINE"] = "1"
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(pynvml.nvmlDeviceGetUUID(handle) for handle in handles)
    gpu_peak = [0, 0]
    host_peak = 0
    gpu_samples = 0
    host_samples = 0
    previous_gpu_sample = None
    previous_host_sample = None
    longest_gpu_gap = longest_host_gap = 0.0
    host_due = time.monotonic()
    started = time.monotonic()
    log_path = output_dir / "run.log"
    with log_path.open("wb") as log:
        with subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT) as worker:
            root = psutil.Process(worker.pid)
            try:
                while worker.poll() is None:
                    tick = time.monotonic()
                    if tick - started > 600:
                        raise TimeoutError(f"Generation timed out. See {log_path}")
                    if previous_gpu_sample is not None:
                        longest_gpu_gap = max(longest_gpu_gap, tick - previous_gpu_sample)
                    previous_gpu_sample = tick
                    for index, handle in enumerate(handles):
                        used = pynvml.nvmlDeviceGetMemoryInfo(handle).used
                        gpu_peak[index] = max(gpu_peak[index], used)
                    gpu_samples += 1
                    if tick >= host_due:
                        if previous_host_sample is not None:
                            longest_host_gap = max(longest_host_gap, tick - previous_host_sample)
                        previous_host_sample = tick
                        try:
                            processes = [root, *root.children(recursive=True)]
                        except psutil.NoSuchProcess:
                            processes = []
                        total_pss = 0
                        for process in processes:
                            try:
                                total_pss += process.memory_full_info().pss
                            except psutil.NoSuchProcess:
                                continue
                        host_peak = max(host_peak, total_pss)
                        host_samples += 1
                        host_due = tick + 0.75
                    time.sleep(max(0, tick + 0.25 - time.monotonic()))
            except BaseException:
                worker.terminate()
                try:
                    worker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    worker.kill()
                raise
            if worker.returncode != 0:
                raise RuntimeError(f"Generation exited with {worker.returncode}. See {log_path}")
    wall_seconds = time.monotonic() - started
    log = log_path.read_text()
    timings = re.findall(r"Total generation time: ([\d.]+) seconds", log)
    assert len(timings) == 1 and "8/8" in log and "Saved generated image" in log
    assert gpu_samples and host_samples and host_peak and all(gpu_peak)
    with Image.open(output) as image:
        assert (image.format, image.mode, image.size) == ("PNG", "RGBA", (1024, 1024))
        image.verify()
    with Image.open(output) as image:
        assert all(low < high for low, high in image.convert("RGB").getextrema())
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
    return {
        "generation_seconds": float(timings[0]),
        "cli_wall_seconds": round(wall_seconds, 3),
        "gpu_peak_gib": [round(value / 2**30, 3) for value in gpu_peak],
        "host_process_tree_peak_pss_gib": round(host_peak / 2**30, 3),
        "gpu_samples": gpu_samples,
        "host_samples": host_samples,
        "longest_gpu_sample_gap_seconds": round(longest_gpu_gap, 3),
        "longest_host_sample_gap_seconds": round(longest_host_gap, 3),
        "pixel_sha256": pixel_hash,
        "png_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--gpus", type=int, nargs=2, required=True)
parser.add_argument("--runs", type=int, required=True)
args = parser.parse_args()
assert len(set(args.gpus)) == 2 and args.runs > 0
pynvml.nvmlInit()
try:
    handles = [pynvml.nvmlDeviceGetHandleByIndex(index) for index in args.gpus]
    assert all(pynvml.nvmlDeviceGetName(handle) == "NVIDIA GeForce RTX 3090" for handle in handles)
    args.output.mkdir()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for number in range(1, args.runs + 1):
        directory = args.output / f"run-{number}"
        metrics = {"revision": head, "run": number, **measure(args.model, directory, handles)}
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics), flush=True)
finally:
    pynvml.nvmlShutdown()
