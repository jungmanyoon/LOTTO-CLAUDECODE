#!/usr/bin/env bash
# 윈도우용과 리눅스용을 지어 bin/ 에 둔다. 윈도우의 Git Bash 에서 돌린다: bash src/native/build.sh <저장소 밖의 작업 폴더> <maturin 과 ziglang 이 든 가상환경>
set -euo pipefail
cd "$(dirname "$0")"
work=$1 venv=$2
export PATH="$HOME/.cargo/bin:$PATH" CARGO_TARGET_DIR="$work/target" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
# 지은 파일은 공개 저장소에 올린다. 오류 문구에 이 PC 의 폴더 이름(사용자 이름)이 들어가지 않게 바꿔 적는다.
# RUSTFLAGS 를 주면 .cargo/config.toml 의 값은 쓰이지 않으므로 같은 CPU 설정을 여기에도 적는다.
export RUSTFLAGS="-C target-cpu=x86-64-v2 --remap-path-prefix=$(cygpath -w "$HOME/.cargo")=cargo --remap-path-prefix=$(cygpath -w "$HOME/.rustup")=rustup --remap-path-prefix=$(cygpath -w "$(cygpath -u "$work")")=build"
export PYO3_PYTHON="$venv/Scripts/python.exe" CARGO_ZIGBUILD_ZIG_PATH="$venv/Lib/site-packages/ziglang/zig.exe"
cargo fmt --check
cargo clippy --release --locked -- -D warnings
cargo build --release --locked
cp "$CARGO_TARGET_DIR/release/lotto_fast.dll" bin/lotto_fast.pyd
rm -rf "$work/wheels"
"$PYO3_PYTHON" -m maturin build --release --locked --zig --target x86_64-unknown-linux-gnu --compatibility manylinux2014 -o "$work/wheels"
"$PYO3_PYTHON" - "$work/wheels" <<'PY'
import glob, sys, zipfile
wheel = zipfile.ZipFile(glob.glob(sys.argv[1] + "/*.whl")[0])
open("bin/lotto_fast.abi3.so", "wb").write(wheel.read("lotto_fast/lotto_fast.abi3.so"))
PY
ls -l bin
if grep -aqi "$(basename "$HOME")\|[A-Z]:[\\/]Users" bin/lotto_fast.pyd bin/lotto_fast.abi3.so; then echo "[!] 지은 파일에 이 PC 의 경로가 남아 있다"; exit 1; fi
