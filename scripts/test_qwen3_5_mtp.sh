#!/bin/bash
# Test Qwen3.5-0.8B MTP speculative decoding on CPU and/or Hexagon.
# prompt.md tasks 4-7: greedy output must match AR token-for-token; compare decode speed.
#
# Usage:
#   ./test_qwen3_5_mtp.sh cpu     [MODEL_DIR] [BIN_DIR]
#   ./test_qwen3_5_mtp.sh hexagon [MODEL_DIR] [BIN_DIR] [ADB_SERIAL]
#
#   MODEL_DIR  MNN model dir (contains llm.mnn + mtp.mnn). default /workspace/dbg/model_fixnorm
#   BIN_DIR    dir with llm_demo / llm_bench (cpu) or android libs (hexagon).
#              cpu default: <repo>/build_mtp_host ; hexagon default: <repo>/build.android.arm64-v8a
#   ADB_SERIAL adb -s serial. default: first attached device.
#
# Env overrides:
#   MAX_TOKENS   default 256
#   THREADS      default 4
#   DRAFTS       default "1 2 3 4"  (draft_predict_length values to benchmark)
#   RUN_PERF     default 1 (set 0 to skip the llm_bench sweep)
#   SSH_TARGET   hexagon mode: user@host of the workstation that runs adb (empty = local adb)
#   SSH_PORT     default 20022
#   DEV_DIR      hexagon mode: on-device work dir, default /data/local/tmp/qwen35_mtp
set -euo pipefail

MNN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-cpu}"
MODEL_DIR="${2:-/workspace/dbg/model_fixnorm}"
MAX_TOKENS="${MAX_TOKENS:-256}"
THREADS="${THREADS:-4}"
DRAFTS="${DRAFTS:-1 2 3 4}"
RUN_PERF="${RUN_PERF:-1}"

[ -f "$MODEL_DIR/llm.mnn" ] || { echo "[test] llm.mnn not found in $MODEL_DIR" >&2; exit 1; }

# Write the AR and per-draft-length MTP configs into the model dir. Paths inside the config
# resolve relative to the config's own directory, so they must live next to llm.mnn.
# Field set mirrors the config the 256-token AR/MTP consistency was verified with:
# dynamic_option/memory change execution paths and must not be dropped.
gen_configs() {
  local dir="$1"
  local backend="$2"
  # Export emits either tokenizer.txt (text) or tokenizer.mtok (binary pipeline); detect it.
  local tok="tokenizer.txt"
  if [ ! -f "$dir/tokenizer.txt" ] && [ -f "$dir/tokenizer.mtok" ]; then
    tok="tokenizer.mtok"
  fi
  local weight=""
  [ -f "$dir/llm.mnn.weight" ] && weight='"llm_weight": "llm.mnn.weight",'
  cat > "$dir/cfg_ar.json" <<EOF
{
 "llm_model": "llm.mnn",
 $weight
 "backend_type": "$backend",
 "thread_num": $THREADS,
 "precision": "low",
 "memory": "low",
 "sampler_type": "greedy",
 "max_new_tokens": $MAX_TOKENS,
 "dynamic_option": 2,
 "tmp_path": "tmp_$backend",
 "tokenizer_file": "$tok",
 "mllm": {
  "backend_type": "cpu",
  "thread_num": $THREADS,
  "precision": "normal",
  "memory": "low"
 }
}
EOF
  for d in $DRAFTS; do
    cat > "$dir/cfg_mtp_d$d.json" <<EOF
{
 "llm_model": "llm.mnn",
 $weight
 "backend_type": "$backend",
 "thread_num": $THREADS,
 "precision": "low",
 "memory": "low",
 "sampler_type": "greedy",
 "max_new_tokens": $MAX_TOKENS,
 "dynamic_option": 2,
 "tmp_path": "tmp_$backend",
 "tokenizer_file": "$tok",
 "speculative_type": "mtp",
 "draft_predict_length": $d,
 "mllm": {
  "backend_type": "cpu",
  "thread_num": $THREADS,
  "precision": "normal",
  "memory": "low"
 }
}
EOF
  done
  # A short multi-prompt file; one prompt per line, deterministic greedy output.
  cat > "$dir/prompt_test.txt" <<'EOF'
The capital of France is
Write a short poem about the sea:
List the three primary colors.
EOF
}

# Degenerate-output guard: mismatched model files (mixed old/new graph, config,
# weights) can make the model emit one repeated character (e.g. "!!!!"). Such
# output must not count as a valid consistency PASS.
is_degenerate() {  # is_degenerate <extracted-text-file>  -> 0 if degenerate
  local uniq_chars
  uniq_chars="$(tr -d '[:space:]' < "$1" | fold -w1 | sort -u | wc -l)"
  [ "$uniq_chars" -le 1 ]
}

# llm_demo stdout mixes the generated text with harness noise (config echo, CPU
# feature banner, AUTOTIME "cost time" traces) and a trailing "###" stats block.
# Keep only the generated text (deterministic under greedy sampling).
extract_text() {
  awk '/^config path is/ {next}
       /^The device supports/ {next}
       /^Prepare for tuning/ {next}
       /^prompt file is/ {next}
       /cost time:/ {next}
       /^#{15,}/ {exit}
       {print}' "$1"
}

run_cpu() {
  local bin_dir="$1"
  gen_configs "$MODEL_DIR" cpu
  local demo="$bin_dir/llm_demo"
  [ -x "$demo" ] || { echo "[test] llm_demo not found: $demo" >&2; exit 1; }
  cd "$MODEL_DIR"   # config-relative model paths require cwd = model dir

  echo "[test] === consistency: AR vs MTP (d1), greedy, $MAX_TOKENS tokens ==="
  "$demo" cfg_ar.json     prompt_test.txt > /tmp/mtp_ar.out  2>&1
  "$demo" cfg_mtp_d1.json prompt_test.txt > /tmp/mtp_d1.out 2>&1
  extract_text /tmp/mtp_ar.out > /tmp/mtp_ar.txt
  extract_text /tmp/mtp_d1.out > /tmp/mtp_d1.txt
  if [ ! -s /tmp/mtp_ar.txt ] || is_degenerate /tmp/mtp_ar.txt; then
    echo "[test] FAIL: AR output empty or degenerate; check /tmp/mtp_ar.out" >&2
    return 1
  fi
  if diff -q /tmp/mtp_ar.txt /tmp/mtp_d1.txt >/dev/null; then
    echo "[test] PASS: MTP(d1) output is identical to AR"
  else
    echo "[test] FAIL: MTP(d1) diverges from AR:"
    diff /tmp/mtp_ar.txt /tmp/mtp_d1.txt | head -20
    return 1
  fi

  if [ "$RUN_PERF" = "1" ]; then
    local bench="$bin_dir/llm_bench"
    if [ ! -x "$bench" ]; then
      echo "[test] WARN: llm_bench not found ($bench), skipping perf sweep" >&2
      return 0
    fi
    echo "[test] === performance: decode speed (tok/s), $THREADS threads ==="
    printf '%-18s %s\n' "config" "decode_speed"
    for cfg in cfg_ar.json $(for d in $DRAFTS; do echo cfg_mtp_d$d.json; done); do
      local spd
      spd="$("$bench" -m "$cfg" -a cpu -c 2 -t "$THREADS" -n "$MAX_TOKENS" 2>/dev/null \
            | grep -iE "decode|tg[0-9]|tok/s" | tail -1 || true)"
      printf '%-18s %s\n' "$cfg" "$spd"
    done
  fi
}

# Device access: the phone is attached to a remote workstation that runs adb.
# Set SSH_TARGET (e.g. user@host) + SSH_PORT to tunnel every adb call through ssh;
# leave SSH_TARGET empty when adb sees the device locally.
SSH_TARGET="${SSH_TARGET:-}"
SSH_PORT="${SSH_PORT:-20022}"
DEV_DIR="${DEV_DIR:-/data/local/tmp/qwen35_mtp}"
NDK="${ANDROID_NDK:-/workspace/software/android-ndk-r26c}"

run_adb() {  # run_adb <adb subcommand...>
  if [ -n "$SSH_TARGET" ]; then
    # shellcheck disable=SC2086
    ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" adb $serial_arg "$@"
  else
    # shellcheck disable=SC2086
    adb $serial_arg "$@"
  fi
}

pull_file() {  # pull_file <device path> <local path>
  if [ -n "$SSH_TARGET" ]; then
    # shellcheck disable=SC2086
    ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "adb $serial_arg pull '$1' /tmp/_pull_$(basename "$1")"
    scp -q -P "$SSH_PORT" "$SSH_TARGET:/tmp/_pull_$(basename "$1")" "$2"
    ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "rm -f /tmp/_pull_$(basename "$1")"
  else
    adb $serial_arg pull "$1" "$2"
  fi
}

run_hexagon() {
  local build="$1"
  serial_arg=""
  [ -n "${ADB_SERIAL:-}" ] && serial_arg="-s $ADB_SERIAL"
  gen_configs "$MODEL_DIR" hexagon
  # MNN's Android layout: shared libs land in OFF/$ANDROID_ABI (NATIVE_LIBRARY_OUTPUT=OFF).
  local mnn_so="" llm_so=""
  local cand
  for cand in "$build/OFF/arm64-v8a/libMNN.so" "$build/libMNN.so"; do
    [ -f "$cand" ] && { mnn_so="$cand"; break; }
  done
  for cand in "$build/OFF/arm64-v8a/libllm.so" "$build/libllm.so"; do
    [ -f "$cand" ] && { llm_so="$cand"; break; }
  done
  [ -n "$mnn_so" ] && [ -n "$llm_so" ] && [ -f "$build/llm_demo" ] || {
    echo "[test] missing libMNN.so/libllm.so/llm_demo under $build (build android-hexagon first)" >&2; exit 1; }
  # Stage everything under one dir, then a single scp + a single adb push: per-file
  # ssh round trips trip the workstation sshd rate limit (connection reset mid-run).
  local stage; stage="$(mktemp -d /tmp/mtp_push.XXXXXX)"
  cp "$mnn_so" "$stage/libMNN.so"
  cp "$llm_so" "$stage/libllm.so"
  cp "$build/llm_demo" "$stage/llm_demo"
  [ -f "$build/llm_bench" ] && cp "$build/llm_bench" "$stage/"
  # llm_demo/libllm also NEED libMNN_Express.so and libc++_shared.so (NDK sysroot).
  for cand in "$build/express/OFF/arm64-v8a/libMNN_Express.so" "$build/express/libMNN_Express.so"; do
    [ -f "$cand" ] && { cp "$cand" "$stage/"; break; }
  done
  local CXX_SO="$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
  [ -f "$CXX_SO" ] && cp "$CXX_SO" "$stage/libc++_shared.so"
  # DSP skeleton + host stub: from the build tree when present, else the runner falls
  # back to the on-device copy from a previous session (DSP code is unchanged).
  local skel
  for skel in "$MNN_ROOT/source/backend/hexagon/htp-ops-lib/outputs/"libMNN_htpops*.so; do
    [ -f "$skel" ] && cp "$skel" "$stage/"
  done
  local f
  # visual.mnn[.weight] is required when llm_config.json has is_visual=true: Omni::load
  # opens ./visual.mnn unconditionally and aborts with "LLM init error" if it is missing,
  # even for text-only prompts.
  for f in llm.mnn llm.mnn.weight mtp.mnn mtp.mnn.weight mtp_final_layernorm.mnn \
            mtp_embedding_layernorm.mnn visual.mnn visual.mnn.weight embeddings_bf16.bin \
            llm_config.json llm.mnn.json tokenizer.txt tokenizer.mtok; do
    [ -f "$MODEL_DIR/$f" ] && cp "$MODEL_DIR/$f" "$stage/"
  done
  for f in "$MODEL_DIR"/cfg_ar.json "$MODEL_DIR"/cfg_mtp_d*.json "$MODEL_DIR/prompt_test.txt"; do
    [ -f "$f" ] && cp "$f" "$stage/"
  done
  # Run everything from a generated script on-device: nesting `sh -c` through
  # ssh+adb shell mangles quotes (ADSP_LIBRARY_PATH alone has semicolons).
  {
    echo "cd $DEV_DIR"
    echo "export LD_LIBRARY_PATH=."
    # If the DSP skeleton wasn't pushed, fall back to a previous session's copy on device.
    echo "ADSP=\"$DEV_DIR;/vendor/lib/rfsa/adsp;/dsp\""
    echo "if [ ! -f $DEV_DIR/libMNN_htpops_skelV81.so ] && [ -f /data/local/tmp/lx_ws/libMNN_htpops_skelV81.so ]; then ADSP=\"\$ADSP;/data/local/tmp/lx_ws\"; fi"
    echo "export ADSP_LIBRARY_PATH=\"\$ADSP\""
    # The hexagon backend dlopens the host stub; reuse an on-device copy if not pushed.
    echo "[ -f $DEV_DIR/libMNN_htpops.so ] || cp /data/local/tmp/lx_ws/libMNN_htpops.so $DEV_DIR/ 2>/dev/null"
    echo "./llm_demo cfg_ar.json     prompt_test.txt > ar.out     2>&1"
    echo "./llm_demo cfg_mtp_d1.json prompt_test.txt > mtp_d1.out 2>&1"
    if [ "$RUN_PERF" = "1" ] && [ -f "$build/llm_bench" ]; then
      local cfg d
      for cfg in cfg_ar.json $(for d in $DRAFTS; do echo cfg_mtp_d$d.json; done); do
        echo "./llm_bench -m $cfg -a hexagon -c 2 -t $THREADS -n $MAX_TOKENS > bench_$cfg.out 2>&1"
      done
    fi
    echo "echo DEVICE_DONE"
  } > "$stage/_runner.sh"

  run_adb shell "mkdir -p $DEV_DIR"
  if [ -n "$SSH_TARGET" ] && [ -f "$stage/llm.mnn" ]; then
    local ws_stage=".lx_mtp_stage"
    local try
    # Wipe the remote stage first: rsync's size+mtime quick check skips same-size
    # files with different content, which silently kept a stale llm.mnn across
    # exports and produced mismatched graph/weight/config on device.
    ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "rm -rf ~/$ws_stage && mkdir -p ~/$ws_stage"
    # The workstation link drops under sustained load; rsync --append-verify resumes
    # partially transferred files instead of restarting them.
    for try in 1 2 3; do
      rsync -a --delete --append-verify --timeout=120 -e "ssh -o BatchMode=yes -p $SSH_PORT" \
        "$stage/" "$SSH_TARGET:~/$ws_stage/" && break
      echo "[test] WARN: stage transfer attempt $try failed, retrying..." >&2
      sleep 5
    done
    for try in 1 2 3; do
      # shellcheck disable=SC2086
      ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "cd ~ && adb $serial_arg push $ws_stage/* $DEV_DIR/" | tail -1 && break
      echo "[test] WARN: device push attempt $try failed, retrying..." >&2
      sleep 5
    done
    # Hard gate: verify every pushed model file on-device before running. A single
    # mismatched file (stale graph + fresh weights, mixed configs) makes the model
    # emit garbage that downstream diff-based checks could mistake for a result.
    # embeddings_bf16.bin is loaded lazily by the engine; a missing file yields
    # zero embeddings and degenerate output, so it must be pushed and verified too.
    local mfiles="llm.mnn llm.mnn.weight mtp.mnn mtp.mnn.weight llm_config.json tokenizer.mtok embeddings_bf16.bin"
    local local_sums dev_sums mismatch=0 f try2
    local_sums="$(cd "$stage" && md5sum $mfiles 2>/dev/null)"
    # The workstation link drops under load; retry the (slow, ~550 MB) device md5sum.
    for try2 in 1 2 3; do
      dev_sums="$(run_adb shell "cd $DEV_DIR && md5sum $mfiles 2>/dev/null" || true)"
      [ -n "$dev_sums" ] && break
      echo "[test] WARN: device md5sum attempt $try2 failed, retrying..." >&2
      sleep 5
    done
    if [ -z "$dev_sums" ]; then
      echo "[test] FAIL: could not read device md5sums (adb/ssh unreachable); aborting" >&2
      return 1
    fi
    while read -r sum name; do
      [ -z "$sum" ] && continue
      if ! echo "$dev_sums" | grep -q "^$sum  $name\$"; then
        echo "[test] WARN: md5 mismatch on device for $name (local $sum)" >&2
        mismatch=1
      fi
    done <<< "$local_sums"
    [ "$mismatch" = "1" ] && { echo "[test] FAIL: device model files do not match $MODEL_DIR; aborting run" >&2; return 1; }
  else
    run_adb push "$stage"/* "$DEV_DIR/" | tail -1
  fi
  rm -rf "$stage"
  echo "[test] === device run: AR + MTP(d1) consistency$([ "$RUN_PERF" = "1" ] && echo " + perf sweep") ==="
  # The runner takes minutes; a dropped ssh link must not silently kill the run
  # (set -e would exit without any verdict). Retry, then fail loudly.
  local runner_out="" try3
  for try3 in 1 2 3; do
    runner_out="$(run_adb shell "sh $DEV_DIR/_runner.sh" 2>&1 | tail -1 || true)"
    [ "$runner_out" = "DEVICE_DONE" ] && break
    echo "[test] WARN: device runner attempt $try3 did not complete ('$runner_out'), retrying..." >&2
    sleep 5
  done
  echo "[test] device runner: $runner_out"

  # Tolerate a flaky pull: missing/empty outputs are caught by the guards below.
  pull_file "$DEV_DIR/ar.out"     /tmp/mtp_dev_ar.out  2>/dev/null || true
  pull_file "$DEV_DIR/mtp_d1.out" /tmp/mtp_dev_d1.out 2>/dev/null || true
  extract_text /tmp/mtp_dev_ar.out  > /tmp/mtp_dev_ar.txt  2>/dev/null || true
  extract_text /tmp/mtp_dev_d1.out > /tmp/mtp_dev_d1.txt 2>/dev/null || true
  # Guard against a false PASS: if the model failed to load, AR and MTP can produce the
  # same (error / harness-only) text and diff would still "pass". Require real generation.
  if grep -qiE "LLM init error|Can't open file|Error for open" /tmp/mtp_dev_ar.out /tmp/mtp_dev_d1.out; then
    echo "[test] FAIL: model load error on device (missing file?); check $DEV_DIR/{ar,mtp_d1}.out" >&2
    return 1
  fi
  if [ ! -s /tmp/mtp_dev_ar.txt ]; then
    echo "[test] FAIL: empty AR output on device; check $DEV_DIR/ar.out" >&2
    return 1
  fi
  if [ "$(wc -c < /tmp/mtp_dev_ar.txt)" -lt 16 ]; then
    echo "[test] FAIL: AR output too short to be real generation ($(wc -c < /tmp/mtp_dev_ar.txt) bytes)" >&2
    return 1
  fi
  if is_degenerate /tmp/mtp_dev_ar.txt; then
    echo "[test] FAIL: AR output is degenerate (single repeated character) — device model files likely mismatched; re-push $MODEL_DIR" >&2
    return 1
  fi
  if diff -q /tmp/mtp_dev_ar.txt /tmp/mtp_dev_d1.txt >/dev/null; then
    echo "[test] PASS: device MTP(d1) output is identical to AR"
  else
    echo "[test] FAIL: device MTP(d1) diverges from AR:"
    diff /tmp/mtp_dev_ar.txt /tmp/mtp_dev_d1.txt | head -20
    return 1
  fi

  if [ "$RUN_PERF" = "1" ] && [ -f "$build/llm_bench" ]; then
    echo "[test] === device performance (tok/s) ==="
    printf '%-18s %s\n' "config" "decode_speed"
    local cfg spd
    for cfg in cfg_ar.json $(for d in $DRAFTS; do echo cfg_mtp_d$d.json; done); do
      pull_file "$DEV_DIR/bench_$cfg.out" "/tmp/_bench_$cfg.out" 2>/dev/null || continue
      spd="$(grep -iE "decode|tg[0-9]|tok/s" "/tmp/_bench_$cfg.out" | tail -1 || true)"
      printf '%-18s %s\n' "$cfg" "$spd"
    done
  fi
  echo "[test] NOTE: DSP chunked (seqLen>1) vs L=1 decode paths may not be bit-identical;"
  echo "[test]       if MTP diverges, check whether the verify block itself drifts (see prompt.md)."
}

case "$MODE" in
  cpu)     run_cpu "${3:-$MNN_ROOT/build_mtp_host}" ;;
  hexagon)
    if [ -n "${4:-}" ]; then ADB_SERIAL="$4"; fi
    run_hexagon "${3:-$MNN_ROOT/build.android.arm64-v8a}"
    ;;
  *) echo "[test] unknown mode '$MODE' (use: cpu | hexagon)" >&2; exit 1 ;;
esac