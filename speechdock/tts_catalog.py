"""Pinned text-to-speech models: multi-file weights plus the runtime that serves them.

Unlike the single-file Whisper catalog, a text-to-speech entry owns a weights *folder* (every
file pinned by size and SHA-256 at one Hugging Face revision) and points at a runtime recipe
(see ``tts_runtimes.py``) that SpeechDock installs onto the same owned model folder.
"""

from pathlib import Path

DATA_DIR = Path(__file__).with_name("tts_data")

_BREEZE_REVISION = "3e28c5151381a722f1d8661b4118c298caa77aa4"
_BREEZE_BASE = f"https://huggingface.co/BreezeBlue/Breeze-TTS-2/resolve/{_BREEZE_REVISION}"

# (path, size in bytes, SHA-256) at the pinned revision. Large files use the LFS SHA-256 published by
# the repository; small files were hashed from the same revision. README and assets are not needed.
_BREEZE_FILES = (
    ("LICENSE", 18719, "f158b88cd51473925e1ce8c39f4c7c9e419304ad71371896c4ff18fa1351dca2"),
    ("config.json", 10161, "57849eb756ca1602efe89afcc5c70379dd127f8deeb9f655204d4340190ea929"),
    ("generation_config.json", 251, "2ef3f2c0ab8d9ad241059138a795433c5410fd9954efb9625674ecd2a9529434"),
    ("model-00001-of-00002.safetensors", 4961989890, "abf813781256e10cbe81f2dbb415f897556225d4dfa0282d67aa8ea164e114a9"),
    ("model-00002-of-00002.safetensors", 2004567152, "36aa73b1a11361e1774db90d9c63c63303b294c022de112aa51904d940edcef1"),
    ("model.safetensors.index.json", 109004, "19977e3d96bb502ed3165b48adff094f6bd71ec3d349940d1a3ba6a0060bd5e3"),
    ("special_tokens_map.json", 886, "194f265bb588d142a16f27d9576104eb3dab3d7ba9961541d2d6e3d5e77e6470"),
    ("tokenizer.json", 33386945, "d3ec9ac3eb2392389b9f5112e85d8b43316494addb587ba7b7a9d61eac23af96"),
    ("tokenizer_config.json", 1157960, "2c084fd6725c2284e8aa6da095a8d036d48fe79665595bfcd50371821b620e44"),
    ("audio_tokenizer/config.json", 2336, "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
    ("audio_tokenizer/configuration.json", 76, "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd"),
    ("audio_tokenizer/model.safetensors", 682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
    ("audio_tokenizer/preprocessor_config.json", 234, "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb"),
)

BREEZE_LICENSE = {
    "id": "breezeblue-research-non-commercial-1.1",
    "name": "BreezeBlue Research and Non-Commercial License 1.1",
    "url": "https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE",
    "file": "breeze-tts-2-LICENSE.txt",
    "sha256": "f158b88cd51473925e1ce8c39f4c7c9e419304ad71371896c4ff18fa1351dca2",
    # Plain-language gist shown above the full text. It is not legal advice and the full text rules.
    "summary": (
        "Research and personal, non-commercial use only. Not for a business, a paid service, or content you "
        "are paid to make.",
        "You may not use it, or its audio, to copy or imitate a real person's voice without that person's "
        "explicit consent, or to mislead people about where audio came from.",
        "You may not offer it to other people as a service, or use its audio to train other speech models.",
    ),
}

def _gib(mib):
    return f"{mib / 1024:.1f}"


TTS_CATALOG = {
    "breeze-tts-2": {
        "id": "breeze-tts-2", "kind": "tts", "name": "Breeze TTS 2", "model_id": "speechdock-breeze-tts-2",
        "description": "Describes a voice in words and reads English text aloud in it.",
        "runtime": "breeze-tts", "architecture": "breeze", "format": "safetensors", "source": "catalog",
        "multilingual": False, "translation_capable": False, "language_detection_capable": False,
        "requires_language": False, "quality": "High", "speed": "Slow",
        "checksum_status": "pinned", "source_host": "huggingface.co", "source_filename": None,
        "filename": None, "sha256": None,
        "weights": {
            "repo": "BreezeBlue/Breeze-TTS-2", "revision": _BREEZE_REVISION,
            "directory": f"breeze-tts-2-{_BREEZE_REVISION[:8]}",
            "files": tuple({"path": p, "size_bytes": s, "sha256": h, "url": f"{_BREEZE_BASE}/{p}"} for p, s, h in _BREEZE_FILES),
        },
        "size_bytes": sum(s for _, s, _ in _BREEZE_FILES),
        # Graphics memory. ``gpu_peak_mib`` is the highest use measured on the real card (8,752 MiB on a Tesla P40);
        # llama-swap refuses to start the model unless ``free_mib`` is free first, which is the peak plus a margin.
        # Real-stack measurement (Tesla P40, 2026-12): the Breeze process peaked at 8,566 MiB over a long run and about 9.0-9.2 GiB
        # was added to the card; the card's free memory without it varied between 10,161 and 10,787 MiB. 9,520 sits above the
        # recommended 9,500 and well under that normal free memory. Do not lower it below 9,300.
        # Adjust these two numbers when a better measurement comes in; everything else follows from them.
        "gpu_peak_mib": 8752, "gpu_margin_mib": 768,
        "ttl": 300, "can_keep_loaded": False, "unload_for_others": True,
        "health": "/health",
        "sample_rate": 24000,
        "license": BREEZE_LICENSE,
        "facts": {
            "gpu_memory": "Needs about {need} GiB of free graphics memory to start and peaks near {peak} GiB while it works.",
            "speed": "Slow: roughly 10 seconds of work for every second of speech on a Tesla P40 (measured 9 to 11).",
            "load": "Takes about one to one and a half minutes to load each time it starts.",
            "limits": "Reads one passage at a time and sometimes gets a word wrong, so every clip is checked after it is made.",
        },
    },
}


for _entry in TTS_CATALOG.values():
    _entry["free_mib"] = _entry["gpu_peak_mib"] + _entry["gpu_margin_mib"]
    _entry["facts"]["gpu_memory"] = _entry["facts"]["gpu_memory"].format(need=_gib(_entry["free_mib"]), peak=_gib(_entry["gpu_peak_mib"]))
