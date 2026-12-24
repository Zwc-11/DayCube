# Libraries and accounts

The default setup installs the backend and viewer libraries into `.venv` and
`node_modules`. Exact resolved versions are committed in `uv.lock` and `package-lock.json`.
It does not install GPU model weights or create external accounts.

| Area | Libraries | State |
| --- | --- | --- |
| Local API | FastAPI, Uvicorn, Pydantic, pydantic-settings, HTTPX | Installed; API tested |
| Contracts | JSON Schema; jsonschema-rs in Python, generated TypeScript types and Ajv validators | Cross-language checks in `npm run check` |
| Search | Python sqlite3 + FTS5, NumPy | One vault database across days ([search.md](search.md)) |
| Viewer | React 18, Vite 6, three.js, React Three Fiber, drei | `apps/viewer` |
| Development | uv, pytest, Ruff, datamodel-code-generator, Playwright | Installed; Chromium smoke tests supported |
| AI adapter | Anthropic SDK | Optional `ai` extra; requires API key and model id |
| Semantic search | FastEmbed (optional `vector` extra), NumPy | bge-small embeddings stored as int8 in the vault database; searched in two passes in NumPy ([search.md](search.md)) |
| Skeleton inference | NumPy, scikit-learn | Optional `skeleton` extra; GPX parsing already uses stdlib |
| Local scene helpers | Pillow, trimesh, NumPy | Optional `moments` extra; GLB generation still planned |
| Capture receiver | Shared FastAPI/Pydantic libraries, PyYAML | Separate `services/capture-win` environment ([capture.md](capture.md)) |
| Native capture | pywin32, psutil, mss, Pillow, pystray, pynput | Separate capture project, optional `windows` extra |
| OCR | RapidOCR ONNX, RapidFuzz | Separate capture project, optional `ocr` extra |
| Gaze | EyeTrax 0.4.0 (MIT), which brings MediaPipe, OpenCV, scikit-learn and numpy<2 | Separate `services/gaze` environment, because of numpy<2 |
| Recon | PyTorch, torchvision, kornia, transformers, pycolmap, OpenCV 5 (headless; its DNN runs LaMa's ONNX for the islands' fill), RapidOCR ONNX (the writing in a video's frames; its `opencv-python` requirement is overridden, it runs on the headless OpenCV 5) | Separate `services/recon` environment, on the PC's GPU ([world.md](world.md)) |
| Live world | The Recon environment, with Depth Anything V2 Metric Outdoor Small (Apache-2.0), torchvision's Mask R-CNN and Faster R-CNN, ALIKED and LightGlue; for painting, `services/recon/diffusion.txt` (diffusers, accelerate, ftfy, sentencepiece) and Wan 2.1 VACE 1.3B (Apache-2.0), which it takes from the disk and does not download | An experiment beside the app ([live-preview.md](live-preview.md#models-and-licences)). Depth Anything V2 Large (CC BY-NC 4.0 by its authors' page) is loaded only with `--depth-model large`, for evaluation |
| Poses | depth-anything-3 0.1.1 (Apache-2.0, as are the DA3-SMALL weights it loads for items and the DA3-BASE and DA3METRIC-LARGE weights `daycube scan-video` loads), which brings numpy<2 and OpenCV 4; its viewer, server and 3D-export requirements are overridden away. Also rfdetr 1.12.1 (Apache-2.0; Roboflow), whose RF-DETR-Seg Medium weights (Apache-2.0, 143 MB; the backbone is DINOv2 with registers, Apache-2.0) mask the people in a video scan ([live](live.md#people-are-movers)). kornia (Apache-2.0) and pycolmap (BSD-3-Clause) put the scan's cameras right from matched keypoints: ALIKED-n16's weights (BSD-3-Clause, 2.7 MB) and LightGlue's (code and weights Apache-2.0, 47.6 MB), fetched at a fixed revision and checked against its SHA-256 before it is opened; `av` (supervision's video reader, never imported, bundles LGPL FFmpeg libraries) is overridden away. The licence text and attribution are written beside the weights (`NOTICE.txt`, and `NOTICE-matching.txt` for the matching models) | Separate, optional `services/poses` environment, because of numpy<2: a video's camera poses for [items](items.md) and for a [video scan](splat.md#a-plain-video-as-a-scan) |
| Painter | torch 2.9.1 (CUDA 12.8), diffusers 0.43.0 and transformers 5.24.1 (the weights it loads are Wan 2.1 VACE 1.3B, Apache-2.0), accelerate, ftfy, sentencepiece, protobuf, imageio with imageio-ffmpeg, Pillow, numpy | Separate, optional `services/painter` environment, because of its size (4.85 GB on Windows, 7.35 GB on Linux, and the model's 19.04 GB): paints what a video never saw, in the background ([imagined-server](imagined-server.md)) |

Install optional backend groups only when working on those integrations:

```powershell
uv sync --extra ai
uv sync --extra vector
uv sync --extra skeleton --extra moments
```

Pass the same `--extra` flags to `uv run` commands that need them. Optional group resolution is
locked; the GPU/native execution paths have not been exercised in this development pass.
See `services/capture-win/README.md` for separate capture setup.

FFmpeg/ffprobe are external binaries, not Python packages. They are not currently on the system
PATH. Install an FFmpeg distribution and add its bin folder before exercising media helpers.
Playwright's bundled FFmpeg is for its own browser tooling and does not supply `ffprobe`.

No external credentials are needed for the sample demo. Anthropic needs `ANTHROPIC_API_KEY` and
`DAYCUBE_ANTHROPIC_MODEL` in your local environment or `.env`. Modal uses its own authenticated
CLI setup. Hugging Face tokens are reserved for a future consented diarization pipeline.
Overpass is a keyless lookup but sends coordinates to the configured endpoint when called.
Nominatim (the islands' `--at`) is keyless too and sends the place name; each answer is kept in
`vault/maps/places`, so a name is sent once.

The frontend dependency manifest is maintained separately. The current synchronized npm lockfile
reports zero audit vulnerabilities. The Python API and tests do not use the frontend build-tool
dependency chain.

Primary implementation references: [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/),
[uv workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/),
[Claude Python API](https://platform.claude.com/docs/en/api/python),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[Depth Anything V2 Small model](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).
