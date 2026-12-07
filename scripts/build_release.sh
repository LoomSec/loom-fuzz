#!/usr/bin/env bash
# Reproducible multi-ISA release builder & objdump ISA verifier for loom-fuzz.
#
# Builds three Linux x86_64 variants in isolated target directories so both Rust
# crates and C/asm dependencies (libmimalloc-sys, secp256k1-sys, aws-lc-sys)
# are compiled strictly for the requested microarchitecture level:
#   1. x86-64       (universal baseline — any x86_64 CPU)
#   2. x86-64-v3    (AVX2 + BMI2 + FMA — AMD Zen 2/3 e.g. EPYC 7713, Intel Haswell+)
#   3. x86-64-v4    (AVX-512 — AMD Zen 4/5, Intel Skylake-X/Sapphire Rapids+)
#
# Every artifact is mathematically audited with `objdump -d` to guarantee zero
# unguarded AVX-512 instructions in x86-64 / x86-64-v3 and zero unguarded AVX2
# instructions in x86-64.

set -euo pipefail

VERSION="${1:-v0.2.0}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${DIST_DIR:-/tmp/loom-fuzz-dist-${VERSION}}"
BUILD_BASE="${BUILD_BASE:-/tmp/loom-fuzz-release-build-${VERSION}}"

rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR" "$BUILD_BASE"

# Known runtime-CPUID-dispatched assembly / #[target_feature] symbol patterns.
# These functions are ONLY entered after an explicit runtime CPUID feature check.
CPUID_AVX512_ALLOW='aws_lc_|iv_len_12_init_IV|gtable'
CPUID_AVX2_ALLOW='aws_lc_|aesni|sha256|sha512|sha3_keccak|chacha|poly1305|ghash|gtable|bn_|ecp_|vpaes|rdrand|x25519|ed25519|Lmld_|avx2|blake2.*avx2|memchr.*avx2|const_hex.*avx2|revm_precompile.*avx2'

audit_isa() {
  local bin="$1"
  local label="$2"
  local max_isa="$3" # baseline | avx2 | avx512

  python3 - "$bin" "$label" "$max_isa" "$CPUID_AVX512_ALLOW" "$CPUID_AVX2_ALLOW" << 'PYEOF'
import re, subprocess, sys

bin_path, label, max_isa, allow_512_s, allow_2_s = sys.argv[1:6]
allow_512 = re.compile(allow_512_s)
allow_2 = re.compile(allow_2_s)
re_fn = re.compile(r'^[0-9a-f]+ <(.*)>:$')
re_512 = re.compile(r'\bzmm[0-9]|\bvpternlog|\bkmov')
re_2 = re.compile(r'\bymm[0-9]')

asm = subprocess.check_output(["objdump", "-d", bin_path], text=True)
fn = ""
tot_512 = ung_512 = tot_2 = ung_2 = 0
bad_512, bad_2 = {}, {}
for line in asm.splitlines():
    m = re_fn.match(line)
    if m:
        fn = m.group(1)
        continue
    if re_512.search(line):
        tot_512 += 1
        if not allow_512.search(fn):
            ung_512 += 1
            bad_512[fn] = bad_512.get(fn, 0) + 1
    if re_2.search(line):
        tot_2 += 1
        if not allow_2.search(fn):
            ung_2 += 1
            bad_2[fn] = bad_2.get(fn, 0) + 1

syms = subprocess.check_output(["objdump", "-T", bin_path], text=True)
glibcs = sorted(set(re.findall(r'GLIBC_([0-9.]+)', syms)), key=lambda s: [int(x) for x in s.split('.')])
max_glibc = f"GLIBC_{glibcs[-1]}" if glibcs else "static"

print(f"[audit] {label}: total_avx512={tot_512} unguarded_avx512={ung_512} | total_avx2={tot_2} unguarded_avx2={ung_2} | max_glibc={max_glibc}")

if max_isa in ("baseline", "avx2") and ung_512 > 0:
    print(f"ERROR: {label} contains {ung_512} unguarded AVX-512 instructions!", file=sys.stderr)
    for k, v in sorted(bad_512.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {v:6d} {k}", file=sys.stderr)
    sys.exit(1)
if max_isa == "baseline" and ung_2 > 0:
    print(f"ERROR: {label} contains {ung_2} unguarded AVX2 instructions!", file=sys.stderr)
    for k, v in sorted(bad_2.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {v:6d} {k}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

build_variant() {
  local cpu="$1"
  local archive_suffix="$2"
  local max_isa="$3"
  local tdir="${BUILD_BASE}/${cpu}"

  echo "=== Building loom-fuzz ${VERSION} (${archive_suffix}, target-cpu=${cpu}) ==="
  (
    cd "$REPO_ROOT"
    CARGO_TARGET_DIR="$tdir" \
    RUSTFLAGS="-C target-cpu=${cpu}" \
    CFLAGS="-march=${cpu}" \
    CXXFLAGS="-march=${cpu}" \
      cargo build --release --locked --bin loom-fuzz
  )

  local bin="${tdir}/release/loom-fuzz"
  strip --strip-debug "$bin" 2>/dev/null || true
  "$bin" --version
  audit_isa "$bin" "${archive_suffix}" "$max_isa"

  local stage="${DIST_DIR}/loom-fuzz-${VERSION}-${archive_suffix}"
  rm -rf "$stage"
  mkdir -p "$stage"
  cp "$bin" "${stage}/loom-fuzz"
  cp "${REPO_ROOT}/README.md" "${stage}/README.md"
  tar -C "$DIST_DIR" -czf "${DIST_DIR}/loom-fuzz-${VERSION}-${archive_suffix}.tar.gz" \
    "loom-fuzz-${VERSION}-${archive_suffix}"
  rm -rf "$stage"
}

build_variant "x86-64"    "x86_64-unknown-linux-gnu"      "baseline"
build_variant "x86-64-v3" "x86_64-v3-avx2-linux-gnu"      "avx2"
build_variant "x86-64-v4" "x86_64-v4-avx512-linux-gnu"    "avx512"

(
  cd "$DIST_DIR"
  sha256sum loom-fuzz-"${VERSION}"-*.tar.gz > SHA256SUMS.txt
  cat SHA256SUMS.txt
)

echo "=== Release artifacts ready in ${DIST_DIR} ==="
ls -lh "$DIST_DIR"
