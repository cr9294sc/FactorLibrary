#!/usr/bin/env bash
# ==============================================================================
# scripts/verify.sh - FactorLibrary 提交前全资产代码与质量认证门禁脚本
#
# 用法:
#   bash scripts/verify.sh [--all | --fast | --rust | --python | --git-only]
# ==============================================================================

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1

# 彩色输出支持
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}${BOLD}[INFO]${NC} $1"
}

log_pass() {
    echo -e "${GREEN}${BOLD}[PASS]${NC} $1"
}

log_fail() {
    printf "${RED}${BOLD}[FAIL]${NC} %s\n" "$1" >&2
    exit 1
}

MODE="${1:---all}"

echo -e "${BOLD}======================================================================${NC}"
echo -e "${BOLD}         FactorLibrary 提交前质量认证门禁 (Mode: ${MODE})          ${NC}"
echo -e "${BOLD}======================================================================${NC}"

# ------------------------------------------------------------------------------
# Gate 1: Git 暂存区与数据资产防泄漏检查
# ------------------------------------------------------------------------------
check_git_safety() {
    log_info "Gate 1: 检查 Git 暂存区与数据资产防泄漏 (Data Leakage & Big Files)..."

    local file size
    # NUL 分隔保留换行等特殊字符，pipefail 确保 Git 读取失败也阻断。
    git diff --cached --diff-filter=d --name-only -z |
        while IFS= read -r -d '' file; do
            case "$file" in
                exports/*|data/*|runs/*|QuantENV/*|local_backtest/*|.venv*|.env*)
                    log_fail "禁止暂存敏感路径: $file" ;;
            esac
            case "${file,,}" in
                *.lic|*.key|*.pem|*.p12|*.pfx|\
                *.parquet|*.sqlite|*.sqlite3|*.db|*.arrow|*.feather|*.h5|*.hdf5|\
                *.bin|*.tar|*.gz|*.zip|*.7z|*.ares|*.mmap|*.memmap|*.npy|*.npz|\
                *.pt|*.pth|*.ckpt|*.safetensors|*.onnx)
                    log_fail "禁止暂存敏感资产: $file" ;;
            esac
            size=$(git cat-file -s ":${file}") || log_fail "无法读取暂存对象: $file"
            if (( size > 1048576 )); then
                log_fail "暂存对象超过 1,048,576 字节 ($size bytes): $file"
            fi
        done
    log_pass "Git 暂存区数据安全审计通过"
}

# ------------------------------------------------------------------------------
# Gate 2: 配置文件 (YAML / TOML) 语法与语义完整性校验
# ------------------------------------------------------------------------------
check_configs() {
    log_info "Gate 2: 校验 YAML / TOML 配置文件语法与语义 (Configs Gate)..."

    # Python 脚本校验 yaml 与 toml
    python - << 'EOF'
from pathlib import Path
import yaml
try:
    import tomllib
except ImportError:
    import tomli as tomllib

# 1. 检验所有 YAML 文件语法
yaml_files = list(Path("configs").rglob("*.yaml")) + list(Path("configs").rglob("*.yml"))
for yf in yaml_files:
    with open(yf, "r", encoding="utf-8") as f:
        yaml.safe_load(f)

# 2. 检验关键 TOML 文件语法
toml_files = [
    Path("pyproject.toml"),
    Path("Cargo.toml"),
    Path("rust/factorlib_core/Cargo.toml"),
]
for tf in toml_files:
    if tf.exists():
        with open(tf, "rb") as f:
            tomllib.load(f)

print(f"Validated {len(yaml_files)} YAML configs and {len(toml_files)} TOML manifests successfully.")
EOF

    # 运行配置语义单元测试 (包括 rule=3 校验、VWAP 计算方法等)
    pytest -q tests/python/test_config.py
    log_pass "YAML/TOML 格式与业务语义校验全部通过"

    log_info "  -> 正在执行 uv lock --check 依赖锁一致性校验..."
    uv lock --check > /dev/null
    log_pass "  uv.lock 依赖锁文件与 pyproject.toml 完全一致"
}

# ------------------------------------------------------------------------------
# Gate 3: Rust 内核代码质量门禁 (rust-analyzer + cargo)
# ------------------------------------------------------------------------------
# 混合项目的 develop 模式会把扩展写回源码目录。隔离本次 wheel，
# 只加载其中的内核包，保留工作区 Python 代码和现有可编辑安装。
build_native_extension() {
    log_info "  -> 增量构建并核对 factorlib_core 原生扩展..."
    native_dir=$(mktemp -d "$VIRTUAL_ENV/verify-core.XXXXXXXX")
    trap 'rm -rf -- "$native_dir"' EXIT
    maturin build --release --quiet --interpreter "$VIRTUAL_ENV/bin/python" --out "$native_dir"
    export PYTHONPATH="$native_dir:$PWD/python:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    # 防止 pytest 的 pythonpath 配置将源码中的旧扩展重新置于首位。
    export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -o pythonpath="
    python - "$native_dir" <<'PYTHON'
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from zipfile import ZipFile

target = Path(sys.argv[1]).resolve()
wheel, = target.glob("*.whl")
with ZipFile(wheel) as archive:
    archive.extractall(target, [n for n in archive.namelist() if n.startswith("factorlib_core/")])

from factorlib_core import factorlib_core

native = Path(factorlib_core.__file__).resolve(strict=True)
if not (target.is_relative_to(Path(".venv").resolve()) and native.is_relative_to(target)
        and native.name.endswith(tuple(EXTENSION_SUFFIXES))):
    raise SystemExit(f"原生扩展未从当前 .venv 的本次构建加载: {native}")
print(f"factorlib_core: {native}")
PYTHON
}

check_rust() {
    log_info "Gate 3: Rust 内核质量认证"
    local manifest="rust/factorlib_core/Cargo.toml"

    command -v rust-analyzer >/dev/null || log_fail "缺少 rust-analyzer"
    rust-analyzer diagnostics rust/factorlib_core || log_fail "rust-analyzer 诊断失败"
    log_pass "  rust-analyzer 诊断通过"

    # 2. cargo check
    log_info "  -> 正在执行 cargo check..."
    cargo check --manifest-path "${manifest}" --all-targets --quiet
    log_pass "  cargo check 编译通过"

    # 3. cargo clippy (零警告硬约束)
    log_info "  -> 正在执行 cargo clippy (-- -D warnings)..."
    cargo clippy --manifest-path "${manifest}" --all-targets --quiet -- -D warnings
    log_pass "  cargo clippy 零警告准入通过"

    # 4. cargo fmt --check
    log_info "  -> 正在执行 cargo fmt 格式校验..."
    cargo fmt --manifest-path "${manifest}" -- --check
    log_pass "  cargo fmt 格式校验通过"

    # 5. cargo test (含 proptest 性质测试)
    if [[ "${MODE}" != "--fast" ]]; then
        log_info "  -> 正在执行 cargo test (含 proptest 算子性质验证)..."
        cargo test --manifest-path "$manifest" --quiet
        build_native_extension
    fi
}

check_python() {
    log_info "Gate 4: Python 静态检查与类型检查"
    local py_targets=(python/factorlib python/factorlib_core tests/python)
    ruff check "${py_targets[@]}"
    ruff format --check "${py_targets[@]}"
    pyright --project pyproject.toml
    log_pass "Ruff 与 Pyright standard 检查通过"
}

check_pytest() {
    log_info "Gate 5: 默认 CPU 测试套件（真实资产与 GPU 专项另验）"
    # 恢复收集行，保留紧凑进度输出和每项跳过原因。
    pytest -q tests/python -v -rs --color=no | awk '
        { print }
        /^collected [0-9]+ items?/ { collected = $2 }
        /^=+ [0-9]+ .* in [0-9.]+s/ {
            for (i = 2; i <= NF; i++) {
                if ($i ~ /^passed,?$/) passed = $(i-1)
                if ($i ~ /^skipped,?$/) skipped = $(i-1)
            }
        }
        END {
            printf "pytest: %d collected, %d passed, %d skipped\n", collected, passed, skipped
            if (skipped) {
                print "默认 CPU 套件不允许跳过，请检查上述 SKIPPED 原因及关键依赖。" > "/dev/stderr"
                exit 1
            }
            if (!collected || !passed) exit 1
        }'
    log_pass "默认 CPU 测试套件通过"
}

check_anti_lookahead() {
    log_info "Gate 6: 执行因果摄动与防未来函数专项审计 (Perturbation Gate)..."
    pytest -q tests/python/test_perturbation.py
    log_pass "因果摄动防未来函数测试通过 (历史特征与标签严格不可被未来扰动影响)"
}

# ------------------------------------------------------------------------------
# Gate 7: 统一 CLI 入口检查
# ------------------------------------------------------------------------------
check_cli_domain() {
    local domain="$1" command
    shift
    factorlib "$domain" --help > /dev/null
    for command in "$@"; do
        factorlib "$domain" "$command" --help > /dev/null
    done
}

check_scripts() {
    log_info "Gate 7: 校验 factorlib 顶层、各域及叶子命令..."
    factorlib --help > /dev/null
    check_cli_domain data build-futures build-stocks-rq build-stocks-barra build-member-ext download-rq audit validate build-anon400
    check_cli_domain factor catalog probe init-seeds register-pool xray decode
    check_cli_domain train gp ml dl pipeline ridge-highdim
    check_cli_domain backtest futures stocks
    check_cli_domain audit overfitting
    check_cli_domain research stocks futures anon400
    if factorlib unknown-domain >/dev/null 2>&1; then
        log_fail "factorlib 非法子命令意外返回成功"
    fi
    factorlib factor probe --list-fixtures >/dev/null
    factorlib factor probe --fixture Volume_Price_2_H5_2 --synthetic >/dev/null
    log_pass "顶层、6 域、25 个叶子命令、非法命令退出及合成探针检查通过"
}

# ------------------------------------------------------------------------------
# 执行调度
# ------------------------------------------------------------------------------
case "${MODE}" in
    --git-only)
        check_git_safety
        ;;
    --rust)
        check_rust
        ;;
    --python)
        check_python
        check_pytest
        ;;
    --fast|--all)
        check_git_safety
        check_configs
        check_rust
        check_python
        if [[ "$MODE" == "--all" ]]; then
            check_pytest
            check_anti_lookahead
        fi
        check_scripts
        ;;
    *)
        log_fail "未知模式: $MODE"
        ;;
esac

log_pass "当前模式 ($MODE) 的门禁全部通过"
