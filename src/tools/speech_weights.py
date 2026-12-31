"""Prepare the pinned checkpoints as Metal-ready, read-only tensors."""
from download_dependencies import BUILD, ROOT, digest, download
import base64
import json
import re
import struct
from pathlib import Path

import numpy as np



def tensors(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        manifest = json.loads(f.read(size))
    dtypes = {"I64": "<i8", "F16": "<f2", "BF16": "<u2", "U32": "<u4", "F32": "<f4"}
    for key, spec in manifest.items():
        if key == "__metadata__":
            continue
        offset, end = spec["data_offsets"]
        data = np.memmap(path, dtype=dtypes[spec["dtype"]], mode="r",
                         offset=8 + size + offset, shape=tuple(spec["shape"]))
        if data.nbytes != end - offset:
            raise ValueError(f"Invalid tensor {key}")
        yield key, data


def qwen(directory):
    for key, data in tensors(directory / "model.safetensors"):
        if data.dtype == np.uint16:
            # Convert in bounded pieces, including the 600 MB token table.
            dtype = np.float32 if key.startswith("speaker_encoder.") else np.float16
            result = np.empty(data.shape, dtype=dtype)
            for i in range(0, len(data), 2048):
                x = (data[i:i+2048].astype(np.uint32) << 16).view(np.float32)
                # Reciprocal scales preserve the gated product while keeping
                # this layer's intermediate activations in the FP16 range.
                if key == "talker.code_predictor.model.layers.2.mlp.up_proj.weight":
                    x /= 8
                elif key == "talker.code_predictor.model.layers.2.mlp.down_proj.weight":
                    x *= 8
                result[i:i+2048] = x
            data = result
        yield key, data


def codec(directory):
    weights = dict(tensors(directory / "speech_tokenizer/model.safetensors"))
    for key, data in weights.items():
        # The encoder only supplies the first 16 (1 semantic + 15 acoustic)
        # codebooks. The decoder only uses their output projections.
        acoustic = re.search(r"acoustic_residual_vector_quantizer.layers.(\d+)", key)
        if acoustic and int(acoustic[1]) >= 15:
            continue
        if key.startswith("encoder.quantizer."):
            if "output_proj." in key or key.endswith(".initialized"):
                continue
            name = key.replace("semantic_residual_vector_quantizer", "rvq_first")
            name = name.replace("acoustic_residual_vector_quantizer", "rvq_rest")
        elif key.startswith("decoder.quantizer."):
            if "input_proj." in key:
                continue
            name = key.replace(".vq.", ".").replace("._codebook.", ".codebook.")
        else:
            name = key
        if key.endswith(".cluster_usage"):
            continue
        if name.endswith((".embedding_sum", ".embed_sum")):
            usage = weights[key.rsplit(".", 1)[0] + ".cluster_usage"]
            data = data / np.maximum(usage[:, None], 1e-5)
            name = name.rsplit(".", 1)[0]
        if data.ndim == 3:
            transposed = (key.startswith("decoder.upsample.") and key.endswith(".0.conv.weight")
                          or key.startswith("decoder.decoder.") and key.endswith(".block.1.conv.weight"))
            data = data.transpose(1, 2, 0) if transposed else data.transpose(0, 2, 1)
            if ".quantizer." in key:
                data = data[:, 0, :]
        yield name, data


def byte_alphabet():
    # Use GPT-2's reversible byte-to-Unicode mapping.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [n for n in range(256) if n not in visible]
    letters = {b: chr(b) for b in visible}
    letters.update({b: chr(256 + i) for i, b in enumerate(extra)})
    return letters


def whisper_tokens(inputs, index):
    letters = byte_alphabet()
    inverse = {v: k for k, v in letters.items()}
    words = json.loads((inputs / "whisper/vocab.json").read_bytes())
    decoded = [""] * len(words)
    for word, i in words.items():
        raw = bytes(inverse[c] for c in word)
        decoded[i] = base64.b64encode(raw).decode()
    index["tokens"] = decoded
    config = json.loads((inputs / "whisper/generation_config.json").read_bytes())
    index["suppress"] = config["suppress_tokens"]


def tokenizers(inputs, index):
    letters = byte_alphabet()
    vocab = json.loads((inputs / "qwen/vocab.json").read_bytes())
    index["bytes"] = [vocab[letters[n]] for n in range(256)]
    merges = []
    for line in (inputs / "qwen/merges.txt").read_text().splitlines():
        if not line or line.startswith("#version:"):
            continue
        a, b = line.split(" ")
        merges.append([vocab[a], vocab[b], vocab[a+b]])
    yield "bpe", np.array(merges, dtype="<u4")


def filters(sample_rate, fft):
    # Slaney's piecewise mel scale and area normalization.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(sample_rate / 2000) / step, 130)
    bins = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp((mel - 15) * step))
    frequencies = np.fft.rfftfreq(fft, 1 / sample_rate)
    ramps = bins[:, None] - frequencies
    slopes = ramps[:-2] / -np.diff(bins)[:-1, None]
    right = ramps[2:] / np.diff(bins)[1:, None]
    normal = 2 / (bins[2:] - bins[:-2])
    yield f"mel.{fft}", (np.maximum(0, np.minimum(slopes, right)) * normal[:, None]).T.astype("<f4")
    yield f"hann.{fft}", np.hanning(fft + 1)[:-1].astype("<f4")


def prepare(directory: Path):
    for model in ("qwen", "whisper"):
        pack(directory, model)


def pack(directory: Path, model: str):
    inputs = BUILD / "inputs"
    revision = {
        "qwen": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16/resolve/1eccf1cb2519b5a4e8a95b5f0544f3303568164f",
        "whisper": "mlx-community/whisper-large-v3-turbo-asr-8bit/resolve/f0fca477e0a885ef4a61088d6cbbc8fc25e53268",
    }[model]
    manifest = ROOT / f"src/models/{model}/{model}.sha256"
    directory = directory / model
    directory.mkdir(exist_ok=True)
    stamp = directory / "speech.sha256"
    key = digest(manifest) + digest(Path(__file__))
    if (stamp.exists() and stamp.read_text() == key and (directory / "weights").exists()
            and (directory / "index").exists()):
        return
    for line in manifest.read_text().splitlines():
        checksum, name = line.split()
        download(f"https://huggingface.co/{revision}/{name.split('/', 1)[1]}", inputs / name, checksum)
    stamp.unlink(missing_ok=True)
    index = {"weights": {}}
    if model == "whisper":
        whisper_tokens(inputs, index)
        groups = [(("whisper." + k, v) for k, v in tensors(inputs / "whisper/model.safetensors")),
                  filters(16000, 400)]
    else:
        groups = [qwen(inputs / "qwen"), codec(inputs / "qwen"), filters(24000, 1024), tokenizers(inputs, index)]
    with (directory / "weights.tmp").open("wb") as out:
        for group in groups:
            for name, value in group:
                offset = (out.tell() + 16383) & ~16383
                if name in index["weights"]:
                    raise ValueError(f"Duplicate tensor {name}")
                index["weights"][name] = (value.dtype.str, offset, value.shape)
                out.seek(offset)
                out.write(np.ascontiguousarray(value).data)
        out.truncate((out.tell() + 16383) & ~16383)
    (directory / "weights.tmp").replace(directory / "weights")
    (directory / "index").write_text(json.dumps(index, separators=(",", ":")))
    stamp.write_text(key)
