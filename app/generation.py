"""On-demand Streamlit inference with the project's trained MusicGen adapter."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import streamlit as st


# Reuse required notebook functions without running the experiment cells.
def notebook_functions(root):
    """Reuse tagged definitions; never execute notebook experiment cells."""
    scope = {"ROOT": Path(root), "Path": Path, "json": json, "os": os}
    groups = [
        ("01_prepare_references.ipynb", "core"),
        ("02_generate_baseline.ipynb", "musicgen"),
        ("02_generate_baseline.ipynb", "generation"),
        ("03_train_lora.ipynb", "lora"),
    ]
    for name, tag in groups:
        doc = json.loads((Path(root) / "notebooks" / name).read_text(encoding="utf-8"))
        cells = [
            c for c in doc["cells"] if tag in c.get("metadata", {}).get("tags", [])
        ]
        if not cells:
            raise ValueError(f"Missing reusable notebook definitions: {name} / {tag}")
        for cell in cells:
            exec(compile("".join(cell["source"]), name + ":" + tag, "exec"), scope)
    return scope


# Verify that the trained LoRA adapter is complete and compatible with the current configuration.
def adapter_details(root, exp, models, config_hash):
    folder = Path(root) / exp["paths"]["adapter"]
    required = [
        "adapter_metadata.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    if any(not (folder / name).is_file() for name in required):
        raise FileNotFoundError(
            "The saved adapter is incomplete. Finish notebook 03 first."
        )
    meta = json.loads((folder / "adapter_metadata.json").read_text(encoding="utf-8"))
    if not meta.get("trained"):
        raise ValueError("Finish LoRA training before generating audio.")
    if meta["base_model"] != models["musicgen"] or meta["config_hash"] != config_hash:
        raise ValueError(
            "The saved adapter does not match the current experiment configuration."
        )
    return meta

# Cache the MusicGen model to avoid repeated loading across Streamlit sessions.
@st.cache_resource(show_spinner=False, max_entries=1)
def load_generator(
    root_text, config_hash, adapter_hash, adapter_config_hash, implementation_hash
):
    """One cached model and one inference lock shared by Streamlit sessions."""
    scope = notebook_functions(Path(root_text))
    exp, models, prompts = scope["read_configs"](Path(root_text))
    if scope["configuration_hash"](exp, models, prompts) != config_hash:
        raise ValueError("Configuration changed. Refresh the page before generating.")
    meta = adapter_details(root_text, exp, models, config_hash)
    if (meta["adapter_hash"], meta["adapter_config_hash"]) != (
        adapter_hash,
        adapter_config_hash,
    ):
        raise ValueError("Adapter changed. Refresh the page before generating.")
    processor, model = scope["load_musicgen"](models, local_files_only=True)
    try:
        scope["load_adapter"](
            Path(root_text) / exp["paths"]["adapter"], model, models, config_hash
        )
    except Exception:
        scope["release_models"](model)
        raise
    return {"scope": scope, "processor": processor, "model": model, "lock": Lock()}

# Validate the user prompt and seed before generating audio.

def validate_request(prompt, seed):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 500:
        raise ValueError("Enter a prompt between 1 and 500 characters.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("The seed must be an integer from 0 to 4294967295.")
    return prompt.strip()

# Save generated audio and its metadata separately from the research experiment outputs.

def save_demo(
    root, exp, models, config_hash, meta, bundle, prompt, seed, y, sr, levels
):
    scope = bundle["scope"]
    created = datetime.now(timezone.utc)
    folder = scope["safe_path"](root, exp["paths"]["outputs"]) / "demo"
    path = folder / (
        created.strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:12] + ".wav"
    )
    metadata = {
        "prompt": prompt,
        "seed": seed,
        "created_at_utc": created.isoformat(),
        "duration_sec": len(y) / sr,
        "sample_rate": sr,
        "base_model": models["musicgen"],
        "adapter_hash": meta["adapter_hash"],
        "config_hash": config_hash,
        "generation": exp["generation"],
        "execution": bundle["model"]._rounded_off_execution,
        "levels": levels,
        "usage": "interactive demo; excluded from experiment analysis",
    }
    try:
        scope["write_wav"](path, y, sr)
        metadata["sha256"] = scope["file_hash"](path)
        scope["save_json"](path.with_suffix(".json"), metadata)
    except Exception:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        raise
    return {"path": str(path), "metadata": metadata}

# Manage audio generation, playback permissions and quality checks using the trained adapter.

def generate_demo(root, prompt, seed):
    prompt = validate_request(prompt, seed)
    scope = notebook_functions(root)
    exp, models, prompts = scope["read_configs"](root)
    study = exp["study"]
    if study["enabled"] and study["approved"] and not study["collection_complete"]:
        raise ValueError(
            "Audio generation is available after listening collection closes."
        )
    from utils import can_play, public_mode

    if public_mode() and not can_play(root, exp, {"condition": "adapted"}, public=True):
        raise ValueError("Public playback is not enabled for the trained adapter.")
    config_hash = scope["configuration_hash"](exp, models, prompts)
    meta = adapter_details(root, exp, models, config_hash)
    implementation_hash = scope["digest"](
        {
            name: scope["file_hash"](Path(root) / "notebooks" / name)
            for name in [
                "01_prepare_references.ipynb",
                "02_generate_baseline.ipynb",
                "03_train_lora.ipynb",
            ]
        }
    )
    bundle = load_generator(
        str(Path(root).resolve()),
        config_hash,
        meta["adapter_hash"],
        meta["adapter_config_hash"],
        implementation_hash,
    )
    if not bundle["lock"].acquire(blocking=False):
        raise RuntimeError(
            "Another clip is being generated. Please try again when it finishes."
        )
    try:
        functions = bundle["scope"]
        y, sr = functions["generate_one"](
            bundle["processor"],
            bundle["model"],
            prompt,
            seed,
            exp["duration_sec"],
            exp["generation"],
        )
        y, levels = functions["prepare_generated_audio"](
            y, exp["audio"]["peak_ceiling"]
        )
        reason = functions["quality"](y, exp["audio"])
        if reason != "ok":
            raise ValueError("The generated clip could not be used: " + reason)
        return save_demo(
            root, exp, models, config_hash, meta, bundle, prompt, seed, y, sr, levels
        )
    finally:
        bundle["lock"].release()

# Provide the Streamlit interface for audio generation, playback and download.

def render_generation(root, exp):
    st.title("Generate audio")
    st.write(
        "Describe the music you want to hear. Your trained MusicGen LoRA adapter will generate the clip."
    )
    st.caption(
        f"Each clip is {exp['duration_sec']} seconds. The first request loads the model; generation may take several minutes."
    )
    with st.form("generate_audio"):
        prompt = st.text_area(
            "Music prompt",
            max_chars=500,
            placeholder="A solo Nepali basuri flute playing a slow folk melody, without accompaniment.",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=2**32 - 1,
            value=1000,
            step=1,
            help="Reuse a seed and prompt on the same model and device for reproducible generation.",
        )
        submitted = st.form_submit_button("Generate clip")
    if submitted:
        try:
            with st.spinner("Generating your clip with the trained adapter…"):
                st.session_state["demo_result"] = generate_demo(root, prompt, int(seed))
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
            st.error("Could not generate audio: " + str(exc))
    result = st.session_state.get("demo_result")
    if result:
        path = Path(result["path"])
        if path.is_file():
            st.subheader("Latest generated clip")
            st.caption(result["metadata"]["prompt"])
            data = path.read_bytes()
            st.audio(data, format="audio/wav")
            st.download_button(
                "Download WAV", data, file_name=path.name, mime="audio/wav"
            )
            st.caption(
                "Saved in outputs/demo/. These clips do not enter the research comparisons."
            )
