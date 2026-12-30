"""Record the component timings and reduced pipeline checks for Omni PR 13349."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from tests.diffusion.models.magi2.test_magi2_model import _oracle
from vllm_omni.diffusion.models.lance.wan_vae import LanceWanVAE
from vllm_omni.diffusion.models.magi2 import pipeline as magi2
from vllm_omni.diffusion.models.magi2.ear_vae import Magi2EarVAE

WAN_REV = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
EAR_REV = "5950873f1bca6d105fb873af8b68f43b05380093"
STATS_REV = "b2622a9d6c127c66ca73d28a73fdd7050f9e171c"
INPUTS = Path("tests/e2e/accuracy/magi2/inputs")
SAMPLES = {"D01": INPUTS / "sample_000.jpeg", "D02": INPUTS / "sample_001.jpeg"}
SIZES = [(960, 544), (1280, 720)]
CACHE_BYTES = 4 * 1024**2
SEED = 42
STEPS = 4
GRID = (3, 4, 4)
AUDIO_LENGTH = 18
FPS = 25
SAMPLE_RATE = 44_100


def tensor_bytes(tensor):
    return tensor.contiguous().cpu().numpy().tobytes()


def media_for(path, text_shape):
    return magi2._RequestMedia(images=[path], first_frame=0, text_features=torch.zeros(text_shape))


@torch.inference_mode()
def time_conditioning(pipe, media, width, height):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    latent = pipe._encode_conditions("fixture", media, width, height)["first_frame"]
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return tensor_bytes(latent), elapsed


def measure(pipe, calls):
    results = []
    for case, path in SAMPLES.items():
        media = media_for(path, (1, 4))
        for width, height in SIZES:
            for deterministic in (False, True):
                torch.use_deterministic_algorithms(deterministic)
                pipe._first_frame_cache = None
                expected, warmup = time_conditioning(pipe, media, width, height)
                fresh = []
                for _ in range(3):
                    latent, elapsed = time_conditioning(pipe, media, width, height)
                    assert latent == expected
                    fresh.append(elapsed)
                pipe._first_frame_cache = magi2._FirstFrameLatentCache(CACHE_BYTES)
                latent, fill = time_conditioning(pipe, media, width, height)
                assert latent == expected
                before_hits = len(calls)
                hits = []
                for _ in range(10):
                    latent, elapsed = time_conditioning(pipe, media, width, height)
                    assert latent == expected
                    hits.append(elapsed)
                assert len(calls) == before_hits
                results.append({
                    "case": case,
                    "width": width,
                    "height": height,
                    "deterministic": deterministic,
                    "warmup_ms": warmup,
                    "fresh_ms": fresh,
                    "fill_ms": fill,
                    "hit_ms": hits,
                    "fresh_median_ms": statistics.median(fresh),
                    "hit_median_ms": statistics.median(hits),
                    "latent_bytes": len(expected),
                    "latent_sha256": hashlib.sha256(expected).hexdigest(),
                })
                print(case, width, height, deterministic, statistics.median(fresh), statistics.median(hits), flush=True)
    return results


@torch.inference_mode()
def run_reduced(pipe, media):
    cfg = replace(magi2.MAGI2_GENERATION_CONFIG, time_channel_dim=16)
    conditions = pipe._encode_conditions("fixture", media, 64, 64)
    options = dict(grid=GRID, audio_len=AUDIO_LENGTH, seed=SEED, cfg=cfg)
    _, noise_video, noise_audio, first = pipe._prepare_denoise(conditions, **options)
    video, audio = pipe._denoise(conditions, steps=STEPS, **options)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    assert torch.equal(video[:, :1], first)
    with pipe._component_on_device(pipe.image_vae) as decoder:
        rgb = magi2._video_to_host(decoder.decode_video(video[None])[0], pin_memory=False)
    pcm = pipe._decode_audio(audio)
    assert rgb.ndim == 4 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8
    assert pcm.ndim == 2 and pcm.shape[-1] == 2 and pcm.dtype == np.float32
    assert np.isfinite(pcm).all()
    data = {
        "conditioning": tensor_bytes(first),
        "initial_video_noise": tensor_bytes(noise_video),
        "initial_audio_noise": tensor_bytes(noise_audio),
        "final_video_latent": tensor_bytes(video),
        "final_audio_latent": tensor_bytes(audio),
        "raw_rgb": rgb.tobytes(),
        "stereo_float32_pcm": pcm.tobytes(),
    }
    return data, rgb, pcm


def save_clip(output, name, rgb, pcm):
    rgb_file = output / f"{name}.rgb"
    pcm_file = output / f"{name}.f32le"
    rgb_file.write_bytes(rgb.tobytes())
    pcm_file.write_bytes(pcm.astype("<f4", copy=False).tobytes())
    _, height, width, _ = rgb.shape
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", str(rgb_file),
        "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", str(pcm_file),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart", str(output / f"{name}.mp4"),
    ], check=True)


def reduced_pairs(pipe, calls, output):
    torch.use_deterministic_algorithms(True)
    pipe._sequence_parallel_size = 1
    pipe._is_output_rank = True
    pipe.transformer = _oracle().to(pipe.device_str)
    ear_path = hf_hub_download("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt", revision=EAR_REV)
    stats = hf_hub_download("sand-ai/MAGI-2", "audio_latent_stats.safetensors", revision=STATS_REV)
    ear_vae = Magi2EarVAE(Path(ear_path).parents[1], stats)
    pipe.audio_vae = magi2._Magi2StagedComponent(ear_vae, pipe.device_str, pin_memory=False)
    results = {}
    for case, path in SAMPLES.items():
        media = media_for(path, (4, 40))
        pipe._first_frame_cache = None
        fresh, fresh_rgb, fresh_pcm = run_reduced(pipe, media)
        pipe._first_frame_cache = magi2._FirstFrameLatentCache(CACHE_BYTES)
        assert run_reduced(pipe, media)[0] == fresh
        before_hits = len(calls)
        hit, hit_rgb, hit_pcm = run_reduced(pipe, media)
        assert hit == fresh and len(calls) == before_hits
        save_clip(output, f"{case}-fresh", fresh_rgb, fresh_pcm)
        save_clip(output, f"{case}-hit", hit_rgb, hit_pcm)
        results[case] = {
            "rgb_shape": list(fresh_rgb.shape),
            "pcm_shape": list(fresh_pcm.shape),
            "fresh_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in fresh.items()},
            "hit_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in hit.items()},
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    wan_path = hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", revision=WAN_REV)
    vae = LanceWanVAE(wan_path, dtype=torch.float32, device="cpu")
    magi2._use_reference_latent_scale(vae)
    pipe = magi2.Magi2VideoPipeline.__new__(magi2.Magi2VideoPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device_str = "cuda:0"
    pipe._keep_codecs = False
    pipe.text_encoder = torch.nn.Identity()
    pipe.image_vae = magi2._Magi2StagedComponent(vae, pipe.device_str, pin_memory=False)
    calls = []
    vae.model.encoder.register_forward_pre_hook(lambda *args: calls.append(1))

    timings = measure(pipe, calls)
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    pairs = reduced_pairs(pipe, calls, args.output)
    result = {
        "omni_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "vllm": version("vllm"),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "wan_vae_revision": WAN_REV,
        "ear_vae_revision": EAR_REV,
        "audio_stats_revision": STATS_REV,
        "cache_bytes": CACHE_BYTES,
        "benchmark_peak_mib": peak_mib,
        "inputs": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in SAMPLES.items()
        },
        "component_timings": timings,
        "reduced_pipeline": {
            "width": 64,
            "height": 64,
            "seed": SEED,
            "steps": STEPS,
            "video_grid": GRID,
            "audio_latents": AUDIO_LENGTH,
            "fps": FPS,
            "sample_rate": SAMPLE_RATE,
            "pairs": pairs,
        },
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
