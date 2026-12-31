"""Build a self-contained arm64 Mach-O with the checkpoints in signed LC_NOTE data."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

from download_dependencies import BUILD, FST_HEADERS, MLX, ROOT, SHERPA, dependencies, digest
from package_executable import package
import sentencepiece
from download_dependencies import LAME, mp3_encoder
import speech_weights
from generate_contract import generate

SRC = ROOT / "src"
CACHE = BUILD / "compiled"
MODELS = SRC / "models"
FULLSTOP = MODELS / "fullstop-en-mlx-q8"
BGE = MODELS / "bge-base-en-v1.5-fp16"
ZIP = MODELS / "zipformer-streaming-en-2023-06-21-int8"

CXX = ["clang++", "-std=c++20", "-arch", "arm64", "-mmacosx-version-min=14.0",
       "-fobjc-arc", "-Wall", "-Wextra", "-O3", "-isystem", MLX / "include",
       "-isystem", SHERPA / "include", "-isystem", FST_HEADERS]


def link(target, inputs, flags, frameworks):
    args = [*CXX, *inputs, *flags, "-o", target]
    for name in frameworks:
        args.extend(["-framework", name])
    subprocess.run(args, check=True)
    libraries = subprocess.check_output(["otool", "-L", target], text=True).splitlines()[1:]
    for line in libraries:
        name = line.strip().split(" (", 1)[0]
        if name == "@rpath/engine.dylib" and target.name == "engine.dylib":
            continue
        if name == "@rpath/libmlx.dylib" and target.name in ("engine.dylib", "precompute"):
            continue
        if not name.startswith(("/usr/lib/", "/System/Library/")):
            raise ValueError(f"Unexpected runtime dependency {name}")


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()


def compile_sources(folder):
    generate(folder)
    includes = ["-isystem", LAME / "include", "-I", SRC / "core", "-isystem", BUILD / "packages/nlohmann_json/include"]
    headers = sorted(SRC.rglob("*.hpp"))
    common = fingerprint(CXX, includes, subprocess.check_output(["clang++", "--version"]),
                         subprocess.check_output(["xcrun", "--show-sdk-path"]),
                         [(p, digest(p)) for p in headers], digest(Path(__file__)),
                         digest(SRC / "tools/download_dependencies.py"), digest(ROOT / "build.sh"))

    def compile_one(source):
        obj = CACHE / source.relative_to(SRC).with_suffix(".o")
        stamp = obj.with_suffix(".sha256")
        key = fingerprint(common, digest(source),
                          digest(folder / "contract.hpp") if source == SRC / "main.mm" else None)
        if not obj.is_file() or not stamp.is_file() or stamp.read_text() != key:
            print("Compiling", source.relative_to(SRC), flush=True)
            obj.parent.mkdir(parents=True, exist_ok=True)
            temp = obj.with_suffix(".tmp")
            subprocess.run([*CXX, *includes, "-I", folder, "-c", source, "-o", temp], check=True)
            stamp.unlink(missing_ok=True)
            temp.replace(obj)
            stamp.write_text(key)
        return obj

    sources = [SRC / "main.mm", *sorted((SRC / "core").rglob("*.mm"))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_one, sources))
    index_inputs = [compile_one(SRC / "tools/precompute_command_embeddings.mm"),
                    *(CACHE / "core/commands" / name for name in
                      ("definitions.o", "matching.o", "text_embeddings.o"))]
    context = command_index(folder, index_inputs)
    host = folder / "host"
    main = CACHE / "main.o"
    objects.remove(main)
    link(host, [main], ["-Wl,-sectcreate,__TEXT,__info_plist," + str(SRC / "tools/Info.plist"),
                       "-Wl,-dead_strip,-headerpad,0x4000,-no_adhoc_codesign"],
         ["Foundation", "AudioToolbox", "Metal"])
    engine = folder / "engine.dylib"
    decoder = [lib for lib in sorted((SHERPA / "lib").glob("*.a"))
               if lib.name not in ("libsherpa-onnx-cxx-api.a", "libsherpa-onnx-portaudio_static.a")]
    link(engine, [*objects, *decoder, LAME / "libmp3lame/.libs/libmp3lame.a"],
         ["-dynamiclib", "-L", MLX / "lib", "-lmlx", "-Wl,-rpath,@loader_path",
          "-Wl,-install_name,@rpath/engine.dylib", "-Wl,-dead_strip"],
         ["Foundation", "AVFoundation", "AVFAudio", "AudioToolbox", "CoreML",
          "Accelerate", "CoreFoundation", "CoreVideo", "Metal", "MetalPerformanceShaders",
          "AppKit", "ApplicationServices", "CoreAudio", "IOKit", "Carbon"])
    return host, engine, context


def command_index(folder, index_inputs):
    stamp = CACHE / "index.sha256"
    key = fingerprint([digest(p) for p in index_inputs], digest(BGE / "model.bin"),
                      digest(BGE / "vocab.txt"), digest(MLX / "lib/libmlx.dylib"),
                      digest(MLX / "lib/mlx.metallib"))
    if not (stamp.is_file() and stamp.read_text() == key and
            (CACHE / "phrases").is_file() and (CACHE / "hints.json").is_file()):
        print("Generating command embeddings", flush=True)
        indexer = folder / "precompute"
        link(indexer, index_inputs,
             ["-Wl,-dead_strip", "-L", MLX / "lib", "-lmlx", "-Wl,-rpath," + str(MLX / "lib")],
             ["Foundation", "Accelerate"])
        context = subprocess.check_output([indexer, BGE / "model.bin", BGE / "vocab.txt",
                                           folder / "phrases"], text=True)
        stamp.unlink(missing_ok=True)
        (folder / "phrases").replace(CACHE / "phrases")
        (CACHE / "hints.json").write_text(context)
        stamp.write_text(key)
    else:
        print("Reusing command embeddings", flush=True)
    return json.loads((CACHE / "hints.json").read_text())


def prepare_hints(directory, context):
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(ZIP / "bpe.model"))
    tokens = (ZIP / "tokens.txt").read_text().splitlines()
    for i in range(tokenizer.get_piece_size()):
        if tokens[i] != f"{tokenizer.id_to_piece(i)} {i}":
            raise ValueError("Zipformer model and tokenizer do not match")
    write_vocab(tokenizer, 3, directory / "zip.vocab")
    encoded = {}
    for group, phrases in context.items():
        lines = []
        for phrase in phrases:
            pieces = tokenizer.encode(phrase.upper(), out_type=str)
            if not pieces or any(tokenizer.piece_to_id(p) == tokenizer.unk_id() for p in pieces):
                raise ValueError(f"Unsupported Zipformer hint: {phrase}")
            lines.append(" ".join(pieces))
        # Sherpa takes newline-separated global hints and slash-separated stream hints.
        encoded[group] = "\n".join(lines) + "\n" if group == "general" else "/".join(lines)
    (directory / "zip.hints").write_text(json.dumps(encoded))



def prepare_fullstop_vocab(directory):
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(FULLSTOP / "spe_32k_lc_en.model"))
    if (tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id(), tokenizer.pad_id()) != (0, 1, 2, 3):
        raise ValueError("Unexpected FullStop special tokens")
    write_vocab(tokenizer, 4, directory / "fullstop.vocab")


def write_vocab(tokenizer, first, path):
    # Store the SentencePiece word boundary marker as a space.
    vocab = [(tokenizer.id_to_piece(i).replace("▁", " "), tokenizer.get_score(i))
             for i in range(first, tokenizer.get_piece_size())]
    path.write_text(json.dumps(vocab, separators=(",", ":")))


def build():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Build on Apple silicon with Xcode Command Line Tools installed.")
    print("Verifying downloads", flush=True)
    dependencies()
    mp3_encoder()
    speech_weights.prepare(CACHE)
    output = ROOT / "dist/hearsay"
    output.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder = Path(tmp)
        print("Compiling native host and command engine", flush=True)
        host, engine, context = compile_sources(folder)
        print("Preparing models", flush=True)
        prepare_hints(folder, context)
        prepare_fullstop_vocab(folder)
        print("Packaging and signing", flush=True)
        result = folder / "hearsay"
        package(host, result, {
            "engine.dylib": engine,
            "speech.index": CACHE / "qwen/index",
            "whisper.index": CACHE / "whisper/index",
            "whisper.weights": CACHE / "whisper/weights",
            "speech.weights": CACHE / "qwen/weights",
            "libmlx.dylib": MLX / "lib/libmlx.dylib",
            "mlx.metallib": MLX / "lib/mlx.metallib",
            "itn.tag": MODELS / "english-itn/tagger.fst",
            "itn.write": MODELS / "english-itn/verbalizer.fst",
            "fullstop": FULLSTOP / "model.safetensors",
            "fullstop.vocab": folder / "fullstop.vocab",
            "speaker": MODELS / "campplus-en-voxceleb/model.onnx",
            "silero": MODELS / "silero-vad-v6-fp32/model.safetensors",
            "bge": BGE / "model.bin",
            "vocab": BGE / "vocab.txt",
            "phrases": CACHE / "phrases",
            "classifier": BGE / "command-classifier.bin",
            "zip.encoder": ZIP / "encoder.onnx",
            "zip.decoder": ZIP / "decoder.onnx",
            "zip.joiner": ZIP / "joiner.onnx",
            "zip.tokens": ZIP / "tokens.txt",
            "zip.hints": folder / "zip.hints",
            "zip.vocab": folder / "zip.vocab",
            "logo.svg": SRC / "img/logo.svg",
        })
        result.replace(output)
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build()
