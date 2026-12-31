"""Fetch and verify the exact native runtime, headers."""
import hashlib
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path.home() / "Library/Caches/cli-hearsay"
DEPS = BUILD / "deps"
MLX = DEPS / "mlx"
SHERPA = DEPS / "sherpa-onnx-v2.0.4-osx-arm64-static-no-tts-lib"
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def download(url, dest, checksum):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and digest(dest) == checksum:
        return
    print("Downloading", dest.relative_to(BUILD), flush=True)
    tmp = dest.with_name(dest.name + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--proto", "=https",
                    "--proto-redir", "=https", "-o", tmp, url], check=True)
    if digest(tmp) != checksum:
        raise ValueError(f"Incorrect SHA-256 for {dest}")
    tmp.replace(dest)


def command_decoder():
    archive = DEPS / (SHERPA.name + ".tar.bz2")
    download(f"https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/{archive.name}",
             archive, "c59422852f4af8d8efbc797785b9e0c0b09c973b2fc01020b375f33b08e71d2c")
    subprocess.run(["tar", "-xjf", archive, "-C", DEPS], check=True)
    download("https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v2.0.4/sherpa-onnx/c-api/c-api.h",
             SHERPA / "include/sherpa-onnx/c-api.h",
             "584fab7e0a2e5efc2655fcf181f5949bf2fb506fbec0994c042cdf57b3ed277b")

# Match the versions linked statically by Sherpa 2.0.4. Only headers are needed.
FST_HEADERS = DEPS / "openfst-1.8.5-2026-11-21/src/include"


def normalization_headers():
    archive = DEPS / "openfst-headers.tar.gz"
    download("https://codeload.github.com/csukuangfj/openfst/tar.gz/refs/tags/v1.8.5-2026-11-21",
             archive, "9ea090fd9b17cf4edfbc47ab49f0645d1b70eb48cd21047c1897509c379a9ef1")
    if not (FST_HEADERS / "fst/fstlib.h").exists():
        subprocess.run(["tar", "-xzf", archive, "-C", DEPS, str(FST_HEADERS.relative_to(DEPS))], check=True)
    download("https://raw.githubusercontent.com/k2-fsa/kaldifst/v1.9.2/kaldifst/csrc/text-normalizer.h",
             FST_HEADERS / "text-normalizer.h",
             "5a8e21b6544fcf5e9df369af85a76d83898302cc21e78ad0c0d9fe387645682e")


def dependencies():
    # Only the C++ headers, Metal shaders and native library are used from
    # this distribution. The product does not import or require Python.
    wheel = DEPS / "mlx.whl"
    download("https://files.pythonhosted.org/packages/82/9f/de0f97f5f59cef6335c5a22ce9f262da0f1743f70e7ab080286f5fb3bdee/mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl",
             wheel, "c662c3543b9c5da2cbe121269cdf099d14447a48dac2d4d3e96965df3629c787")
    with ZipFile(wheel) as z:
        for path in z.namelist():
            if path.startswith("mlx/include/") or path in ("mlx/lib/libmlx.dylib", "mlx/lib/mlx.metallib"):
                z.extract(path, DEPS)
        (MLX / "LICENSE").write_bytes(z.read(next(p for p in z.namelist() if p.endswith("/LICENSE"))))

    command_decoder()
    normalization_headers()

LAME = DEPS / "lame-3.100"

def mp3_encoder():
    archive = DEPS / "lame.tar.gz"
    download("https://deb.debian.org/debian/pool/main/l/lame/lame_3.100.orig.tar.gz", archive,
             "ddfe36cab873794038ae2c1210557ad34857a4b6bdc515785d1da9e175b1da1e")
    if (LAME / "libmp3lame/.libs/libmp3lame.a").is_file():
        return
    subprocess.run(["tar", "-xzf", archive, "-C", DEPS], check=True)
    # libtool's macOS probe uses sysctl, which can be blocked in build sandboxes.
    env = dict(os.environ, CC="clang", CFLAGS="-O3 -arch arm64 -mmacosx-version-min=14.0",
               lt_cv_sys_max_cmd_len=str(os.sysconf("SC_ARG_MAX") * 3 // 4))
    subprocess.run(["./configure", "--build=aarch64-apple-darwin", "--disable-shared",
                    "--enable-static", "--disable-frontend", "--disable-decoder",
                    "--disable-gtktest", "--disable-dependency-tracking"],
                   cwd=LAME, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["make", "-C", "libmp3lame", "-j4"], cwd=LAME, env=env,
                   check=True, stdout=subprocess.DEVNULL)
