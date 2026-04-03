#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch


MIN_MATRIX_SIZE = 4096
DEFAULT_MIN_UTIL = 35.0
DEFAULT_MAX_UTIL = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep an NVIDIA GPU busy with repeated CUDA matmuls."
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Matmul datatype. H100 is best with bf16.",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=None,
        help="Square matrix size. Default is picked from GPU model/memory.",
    )
    parser.add_argument(
        "--max-matrix-size",
        type=int,
        default=16384,
        help="Autotune upper bound for matrix size.",
    )
    parser.add_argument(
        "--matrix-step",
        type=int,
        default=1024,
        help="How much autotune increases matrix size each time.",
    )
    parser.add_argument(
        "--streams",
        type=int,
        default=1,
        help="CUDA streams to keep in flight.",
    )
    parser.add_argument(
        "--max-streams",
        type=int,
        default=3,
        help="Autotune upper bound for CUDA streams.",
    )
    parser.add_argument(
        "--ops-per-stream",
        type=int,
        default=2,
        help="Matmuls launched per stream before each sync/report.",
    )
    parser.add_argument(
        "--target-util",
        type=float,
        default=None,
        help="Backward-compatible alias for --min-util.",
    )
    parser.add_argument(
        "--min-util",
        type=float,
        default=DEFAULT_MIN_UTIL,
        help="Lower utilization bound. Workload increases below this point.",
    )
    parser.add_argument(
        "--max-util",
        type=float,
        default=DEFAULT_MAX_UTIL,
        help="Upper utilization bound. Workload backs off above this point.",
    )
    parser.add_argument(
        "--idle-sleep",
        type=float,
        default=0.005,
        help="Seconds to sleep between launch cycles to save power.",
    )
    parser.add_argument(
        "--sleep-step",
        type=float,
        default=0.002,
        help="How much idle sleep changes during autotune.",
    )
    parser.add_argument(
        "--max-idle-sleep",
        type=float,
        default=0.25,
        help="Upper bound for idle sleep during autotune.",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=5.0,
        help="Seconds between utilization reports.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="How many seconds to run. 0 means run forever.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=3.0,
        help="Warmup time before utilization-based autotune starts.",
    )
    parser.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-adjust workload to stay inside the utilization band.",
    )
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    return mapping[name]


def read_gpu_metrics(device_index: int) -> tuple[int | None, int | None]:
    cmd = [
        "nvidia-smi",
        f"--id={device_index}",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        raw = subprocess.check_output(
            cmd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None, None

    if not raw:
        return None, None

    parts = [part.strip() for part in raw.split(",")]
    if len(parts) < 2:
        return None, None

    try:
        util = int(parts[0])
        used_mem = int(parts[1])
    except ValueError:
        return None, None

    return util, used_mem


def pick_default_matrix_size(device_name: str, total_memory_gb: float) -> int:
    if "H100" in device_name and total_memory_gb >= 70:
        return 8192
    if total_memory_gb >= 60:
        return 7168
    if total_memory_gb >= 40:
        return 6144
    if total_memory_gb >= 24:
        return 5120
    return 8192


def increase_workload(
    config: WorkloadConfig,
    max_streams: int,
    max_matrix_size: int,
    matrix_step: int,
) -> WorkloadConfig:
    if config.ops_per_stream < 4:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=config.matrix_size,
            streams=config.streams,
            ops_per_stream=config.ops_per_stream + 1,
            dtype=config.dtype,
        )

    if config.streams < max_streams:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=config.matrix_size,
            streams=config.streams + 1,
            ops_per_stream=config.ops_per_stream,
            dtype=config.dtype,
        )

    if config.matrix_size < max_matrix_size:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=min(max_matrix_size, config.matrix_size + matrix_step),
            streams=config.streams,
            ops_per_stream=config.ops_per_stream,
            dtype=config.dtype,
        )

    return config


def decrease_workload(
    config: WorkloadConfig,
    min_matrix_size: int,
    matrix_step: int,
) -> WorkloadConfig:
    if config.matrix_size > min_matrix_size:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=max(min_matrix_size, config.matrix_size - matrix_step),
            streams=config.streams,
            ops_per_stream=config.ops_per_stream,
            dtype=config.dtype,
        )

    if config.streams > 1:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=config.matrix_size,
            streams=config.streams - 1,
            ops_per_stream=config.ops_per_stream,
            dtype=config.dtype,
        )

    if config.ops_per_stream > 1:
        return WorkloadConfig(
            device_index=config.device_index,
            matrix_size=config.matrix_size,
            streams=config.streams,
            ops_per_stream=config.ops_per_stream - 1,
            dtype=config.dtype,
        )

    return config


@dataclass
class WorkloadConfig:
    device_index: int
    matrix_size: int
    streams: int
    ops_per_stream: int
    dtype: torch.dtype


class MatmulKeepAlive:
    def __init__(self, config: WorkloadConfig):
        self.config = config
        self.device = torch.device(f"cuda:{config.device_index}")
        self.streams: list[torch.cuda.Stream] = []
        self.buffers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._build()

    def _build(self) -> None:
        n = self.config.matrix_size
        scale = 1.0 / math.sqrt(n)

        torch.cuda.set_device(self.config.device_index)
        self.streams = [
            torch.cuda.Stream(device=self.config.device_index)
            for _ in range(self.config.streams)
        ]
        self.buffers = []

        with torch.inference_mode():
            for stream in self.streams:
                with torch.cuda.stream(stream):
                    a = torch.randn(
                        (n, n),
                        device=self.device,
                        dtype=self.config.dtype,
                    ).mul_(scale)
                    b = torch.randn(
                        (n, n),
                        device=self.device,
                        dtype=self.config.dtype,
                    ).mul_(scale)
                    out = torch.empty(
                        (n, n),
                        device=self.device,
                        dtype=self.config.dtype,
                    )
                    self.buffers.append((a, b, out))

        torch.cuda.synchronize(self.device)

    def launch(self, should_stop: Callable[[], bool] | None = None) -> bool:
        with torch.inference_mode():
            for stream, (a, b, out) in zip(self.streams, self.buffers):
                with torch.cuda.stream(stream):
                    for _ in range(self.config.ops_per_stream):
                        if should_stop is not None and should_stop():
                            return False
                        torch.mm(a, b, out=out)
        return True

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        self.synchronize()
        self.buffers.clear()
        self.streams.clear()
        torch.cuda.empty_cache()


def build_workload(config: WorkloadConfig) -> MatmulKeepAlive:
    current = WorkloadConfig(
        device_index=config.device_index,
        matrix_size=config.matrix_size,
        streams=config.streams,
        ops_per_stream=config.ops_per_stream,
        dtype=config.dtype,
    )

    while True:
        try:
            return MatmulKeepAlive(current)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current.streams > 1:
                current.streams -= 1
                continue
            if current.matrix_size > MIN_MATRIX_SIZE:
                current.matrix_size = max(
                    MIN_MATRIX_SIZE,
                    current.matrix_size - 2048,
                )
                continue
            raise


def main() -> int:
    args = parse_args()

    if args.target_util is not None:
        args.min_util = args.target_util

    if args.max_util <= args.min_util:
        print("max-util must be greater than min-util.", file=sys.stderr)
        return 1

    if not torch.cuda.is_available():
        print("CUDA is not available from this Python process.", file=sys.stderr)
        return 1

    if args.streams < 1 or args.max_streams < 1 or args.ops_per_stream < 1:
        print("streams, max-streams, and ops-per-stream must be >= 1.", file=sys.stderr)
        return 1

    if args.idle_sleep < 0 or args.sleep_step <= 0 or args.max_idle_sleep < 0:
        print("idle-sleep and max-idle-sleep must be >= 0, sleep-step must be > 0.", file=sys.stderr)
        return 1

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(args.device)

    device_name = torch.cuda.get_device_name(args.device)
    props = torch.cuda.get_device_properties(args.device)
    total_memory_gb = props.total_memory / (1024**3)
    dtype = dtype_from_name(args.dtype)
    matrix_size = args.matrix_size or pick_default_matrix_size(device_name, total_memory_gb)

    config = WorkloadConfig(
        device_index=args.device,
        matrix_size=matrix_size,
        streams=min(args.streams, args.max_streams),
        ops_per_stream=args.ops_per_stream,
        dtype=dtype,
    )
    workload = build_workload(config)

    stop_requested = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print(
        "starting keepalive:",
        f"device={args.device} ({device_name})",
        f"dtype={args.dtype}",
        f"matrix_size={workload.config.matrix_size}",
        f"streams={workload.config.streams}",
        f"ops_per_stream={workload.config.ops_per_stream}",
        f"util_band={args.min_util:.1f}%-{args.max_util:.1f}%",
        flush=True,
    )

    warmup_until = time.monotonic() + max(args.warmup_seconds, 0.0)
    report_every = max(args.report_interval, 1.0)
    idle_sleep = min(args.idle_sleep, args.max_idle_sleep)
    start_time = time.monotonic()
    last_report = start_time
    below_band_windows = 0
    above_band_windows = 0

    try:
        while not stop_requested:
            if idle_sleep > 0:
                time.sleep(idle_sleep)

            launched = workload.launch(lambda: stop_requested)
            if not launched:
                break
            now = time.monotonic()

            if args.duration > 0 and now - start_time >= args.duration:
                break

            if now - last_report < report_every:
                continue

            workload.synchronize()
            util, used_mem = read_gpu_metrics(args.device)
            elapsed = now - start_time
            print(
                f"[{elapsed:7.1f}s] util={util if util is not None else 'NA'}% "
                f"mem={used_mem if used_mem is not None else 'NA'} MiB "
                f"matrix={workload.config.matrix_size} "
                f"streams={workload.config.streams} "
                f"ops={workload.config.ops_per_stream} "
                f"idle_sleep={idle_sleep:.3f}s",
                flush=True,
            )

            if args.autotune and now >= warmup_until and util is not None:
                if util < args.min_util:
                    above_band_windows = 0

                    if idle_sleep > 0:
                        idle_sleep = max(0.0, idle_sleep - args.sleep_step)
                        print(
                            "utilization below band, reducing idle sleep to "
                            f"{idle_sleep:.3f}s",
                            flush=True,
                        )
                        below_band_windows = 0
                    else:
                        below_band_windows += 1
                elif util > args.max_util:
                    below_band_windows = 0
                    above_band_windows += 1
                else:
                    below_band_windows = 0
                    above_band_windows = 0

                if below_band_windows >= 2:
                    next_config = increase_workload(
                        workload.config,
                        max_streams=args.max_streams,
                        max_matrix_size=args.max_matrix_size,
                        matrix_step=max(args.matrix_step, 256),
                    )

                    if next_config != workload.config:
                        print(
                            "utilization below band, increasing workload to "
                            f"matrix={next_config.matrix_size}, "
                            f"streams={next_config.streams}, "
                            f"ops={next_config.ops_per_stream}",
                            flush=True,
                        )
                        workload.close()
                        workload = build_workload(next_config)
                    below_band_windows = 0
                elif above_band_windows >= 2:
                    new_idle_sleep = min(args.max_idle_sleep, idle_sleep + args.sleep_step)

                    if new_idle_sleep > idle_sleep:
                        idle_sleep = new_idle_sleep
                        print(
                            "utilization above band, increasing idle sleep to "
                            f"{idle_sleep:.3f}s",
                            flush=True,
                        )
                    else:
                        next_config = decrease_workload(
                            workload.config,
                            min_matrix_size=MIN_MATRIX_SIZE,
                            matrix_step=max(args.matrix_step, 256),
                        )

                        if next_config != workload.config:
                            print(
                                "utilization above band, decreasing workload to "
                                f"matrix={next_config.matrix_size}, "
                                f"streams={next_config.streams}, "
                                f"ops={next_config.ops_per_stream}",
                                flush=True,
                            )
                            workload.close()
                            workload = build_workload(next_config)

                    above_band_windows = 0

            last_report = now
    finally:
        workload.close()

    print("keepalive stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
