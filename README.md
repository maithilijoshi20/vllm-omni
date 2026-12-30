# MAGI-2 first-frame cache validation

These results accompany vllm-project/vllm-omni#13349. The measured Omni commit, software versions, hardware, checkpoint revisions, input hashes, full timings, and parity hashes are in [results.json](results.json).

## Component timing

Each D01 and D02 first frame was tested at 960x544 and 1280x720 with deterministic algorithms off and on. The timer spans the serial conditioning call and CUDA completion. It includes image loading, crop and resize, and VAE staging and encoding when needed. Text features are precomputed. Timing excludes denoising, decoding, and muxing.

Each setting has one uncached warmup, three timed fresh calls, one cache fill, and ten timed hits. The script compares all latents with the corresponding uncached warmup and checks that hits make zero encoder calls. The PR reports the range of the per-setting medians.

## Reduced pipeline output pairs

The clips use the repository's tiny initialized MAGI-2 transformer fixture, zero text features, seed 42, four denoising steps, and the pinned Wan and EAR codecs. The test holds one 64x64 first frame, then compares the fresh, cache-fill, and cache-hit runs. It checks the initial video and audio noise, first-frame conditioning, both final latents, raw RGB, and stereo PCM byte for byte before muxing. These are reduced test clips. Full released-checkpoint serving remains unverified.

| Input | Fresh encode | Cache hit |
| --- | --- | --- |
| D01 | [MP4](D01-fresh.mp4) · [RGB](D01-fresh.rgb) · [PCM](D01-fresh.f32le) | [MP4](D01-hit.mp4) · [RGB](D01-hit.rgb) · [PCM](D01-hit.f32le) |
| D02 | [MP4](D02-fresh.mp4) · [RGB](D02-fresh.rgb) · [PCM](D02-fresh.f32le) | [MP4](D02-hit.mp4) · [RGB](D02-hit.rgb) · [PCM](D02-hit.f32le) |

The RGB files contain packed RGB24. The PCM files contain interleaved little-endian float32 stereo at 44,100 Hz. The playable MP4s are H.264/AAC previews of those bytes.

## Reproduce

Check out the Omni revision recorded in the results and install its test dependencies on CUDA. Run [measure.py](measure.py) from the Omni repo root with FFmpeg on PATH. The script fetches only the pinned codecs and audio statistics.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. python /path/to/measure.py --output /path/to/output
cmp /path/to/output/D01-fresh.rgb /path/to/output/D01-hit.rgb
cmp /path/to/output/D01-fresh.f32le /path/to/output/D01-hit.f32le
cmp /path/to/output/D02-fresh.rgb /path/to/output/D02-hit.rgb
cmp /path/to/output/D02-fresh.f32le /path/to/output/D02-hit.f32le
```
