"""Pinned runtimes that serve text-to-speech models.

Every input is fixed by checksum: the private Python build, the package list (every package with its
hashes), and the model's own source code at one commit. A recipe is data; ``tts_runtime.build_runtime``
turns it into a folder under ``.runtimes`` on the owned model mount. Changing any pin changes the recipe
fingerprint, so an older install is never taken for the new one.

Placeholders in ``launch``: ``{runtime}`` is the installed runtime folder, ``{weights}`` the model's weight
folder. ``${PORT}`` is filled in by llama-swap. ``approx`` is for progress and size labels only.
"""

_BREEZE_SCRATCH = "/tmp/breeze-tts"

BREEZE_TTS = {
    "id": "breeze-tts-2-a43d19e-cu126-py312",
    "python": {
        # python-build-standalone release 20261211; the checksum is the one in that release's SHA256SUMS.
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261211/"
               "cpython-3.12.16%2B20261211-x86_64-unknown-linux-gnu-install_only.tar.gz",
        "sha256": "cd959f38722c05b785b263c2514ef9fae32ee0f216de415986e673d6af73dda7",
        "size_bytes": 59874132,
        "strip": 1,
    },
    "requirements": {
        # 104 packages, each with hashes; torch and torchaudio come from the PyTorch cu126 index (the build for
        # the Tesla P40), everything else from PyPI. The index addresses are inside the file.
        "file": "breeze-tts-2-requirements.txt",
        "sha256": "67f429357e9e2eb14da15b4c4bef650ef36f89020d3553e5f5ac77e400ec4bff",
        "uv_args": ["--index-strategy", "unsafe-best-match", "--link-mode", "copy"],
    },
    "source": {
        "url": "https://github.com/breezeblue-ai/breeze-tts/archive/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21.tar.gz",
        "sha256": "4e964ce6ca3728ffb5977dad85ea51afe967d9367510f268c7e47cfba8654713",
        "size_bytes": 189249,
        "strip": 1,
    },
    "launch": {
        # LD_LIBRARY_PATH of the llama-swap container is removed: it points at that image's own CUDA libraries,
        # which must not shadow the ones that ship with this torch.
        "env": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": "{runtime}/site:{runtime}/src",
            "HF_HOME": f"{_BREEZE_SCRATCH}/hf",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{_BREEZE_SCRATCH}/tmp",
            "NUMBA_CACHE_DIR": f"{_BREEZE_SCRATCH}/numba",
            "MPLCONFIGDIR": f"{_BREEZE_SCRATCH}/mpl",
            "XDG_CACHE_HOME": f"{_BREEZE_SCRATCH}/cache",
            "TRITON_CACHE_DIR": f"{_BREEZE_SCRATCH}/triton",
            "TOKENIZERS_PARALLELISM": "false",
            "GRADIO_ANALYTICS_ENABLED": "False",
        },
        "argv": ["env", "-u", "LD_LIBRARY_PATH", "{runtime}/python/bin/python3.12", "-m", "breeze_infer.api",
                 "{weights}", "--host", "127.0.0.1", "--port", "${PORT}"],
        "scratch_dirs": [f"{_BREEZE_SCRATCH}/{name}" for name in ("hf", "tmp", "numba", "mpl", "cache", "triton")],
    },
    # Measured on a real build: the folders on disk, and the most the download cache holds while packages install
    # (the cache is removed afterwards). Used for progress, size labels and the free-space check only.
    "approx": {"python_bytes": 200214641, "download_bytes": 6888208793, "installed_bytes": 7161642773, "source_bytes": 667639},
}

RUNTIMES = {"breeze-tts": BREEZE_TTS}
