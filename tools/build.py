"""Build a self-contained arm64 Mach-O with the checkpoints in signed LC_NOTE data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import subprocess
import tempfile

from dependencies import BUILD, INPUTS, LAME, MLX, ORT, ROOT, dependencies
from package_macos import package
from weights import prepare

SRC = ROOT / "src"
CXX = ["clang++", "-std=c++20", "-arch", "arm64", "-mmacosx-version-min=14.0",
       "-fobjc-arc", "-Wall", "-Wextra", "-O3", "-isystem", MLX / "include",
       "-isystem", ORT / "include", "-isystem", LAME / "include"]


def link(target, inputs, flags, frameworks):
    args = [*CXX, *inputs, *flags, "-o", target]
    for name in frameworks:
        args.extend(["-framework", name])
    subprocess.run(args, check=True)
    libraries = subprocess.check_output(["otool", "-L", target], text=True).splitlines()[1:]
    for line in libraries:
        name = line.strip().split(" (", 1)[0]
        if name in ("@rpath/libmlx.dylib", "@rpath/engine.dylib") and target.suffix == ".dylib":
            continue
        if not name.startswith(("/usr/lib/", "/System/Library/")):
            raise ValueError(f"Unexpected runtime dependency {name}")


def compile_sources(folder):
    def compile_one(source):
        obj = folder / (source.stem + ".o")
        subprocess.run([*CXX, "-c", source, "-o", obj], check=True)
        return obj

    sources = sorted(p for p in SRC.iterdir() if p.suffix in (".cpp", ".mm"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_one, sources))
    host = folder / "host"
    main = folder / "main.o"
    objects.remove(main)
    link(host, [main], ["-Wl,-sectcreate,__TEXT,__info_plist," + str(SRC / "Info.plist"),
                       "-Wl,-dead_strip,-headerpad,0x4000,-no_adhoc_codesign"],
         ["Foundation", "AudioToolbox"])
    engine = folder / "engine.dylib"
    link(engine, [*objects, ORT / "lib/libonnxruntime.a", LAME / "libmp3lame/.libs/libmp3lame.a"],
         ["-dynamiclib", "-L", MLX / "lib", "-lmlx", "-Wl,-rpath,@loader_path",
          "-Wl,-install_name,@rpath/engine.dylib", "-Wl,-dead_strip"],
         ["Foundation", "AVFoundation", "AVFAudio", "AudioToolbox", "CoreML",
          "Accelerate", "CoreFoundation", "CoreVideo", "Metal", "MetalPerformanceShaders"])
    return host, engine


def build():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Build on Apple silicon with Xcode Command Line Tools installed.")
    print("Verifying downloads", flush=True)
    dependencies()
    output = ROOT / "dist/hearsay"
    output.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        folder = Path(tmp)
        print("Compiling native host and speech engine", flush=True)
        host, engine = compile_sources(folder)
        print("Preparing models", flush=True)
        prepare(INPUTS, folder)
        print("Packaging and signing", flush=True)
        result = folder / "hearsay"
        package(host, result, {
            "engine.dylib": engine,
            "libmlx.dylib": MLX / "lib/libmlx.dylib",
            "mlx.metallib": MLX / "lib/mlx.metallib",
            "index": folder / "index",
            "weights": folder / "weights",
            "silero": INPUTS / "silero.onnx",
            "logo.svg": SRC / "images/logo.svg",
            "notices": BUILD / "notices",
        })
        result.replace(output)
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
