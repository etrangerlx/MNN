#!/bin/bash
# Run the Qwen3.5-0.8B test cases (scripts/testset/testcases.tsv) through llm_demo,
# one case per invocation so each case gets its own output file and speed stats.
#
# Usage:
#   ./run_testset.sh host    [CFG_JSON] [MODEL_DIR] [BIN_DIR]
#   ./run_testset.sh device  [CFG_JSON] [ADB_SERIAL]
#
#   host    : CFG_JSON / MODEL_DIR default to the x86 model_fixnorm layout,
#             BIN_DIR default /workspace/build_x86dbg (needs an omni-enabled build
#             for image cases: cmake -DMNN_BUILD_LLM_OMNI=ON).
#   device  : binaries + model live in DEV_DIR (/data/local/tmp/qwen35_mtp); adb
#             access goes through SSH_TARGET/SSH_PORT like test_qwen3_5_mtp.sh.
#             The device llm_demo/libMNN must be an omni build for image cases.
#
# Env overrides:
#   TESTCASES  default <repo>/scripts/testset/testcases.tsv
#   RESULTS    default <repo>/scripts/testset/results/<mode>-<cfg>-<timestamp>
#   IMAGE_DIR  default <repo>/resource/images
#   MAX_TOKENS default 128
#   SSH_TARGET SSH_PORT DEV_DIR : device mode, same meaning as test_qwen3_5_mtp.sh
#
# Per-case stats: llm_demo's ##### block gives prefill/decode tok/s. Device mode
# also samples peak RSS and max process CPU% while each case runs. The CDSP (NPU)
# exposes no utilization counter in sysfs on this device, so the CPU% contrast
# between backends is the recorded offload evidence.
set -euo pipefail

MNN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-host}"
CFG_JSON="${2:-}"
TESTCASES="${TESTCASES:-$MNN_ROOT/scripts/testset/testcases.tsv}"
MAX_TOKENS="${MAX_TOKENS:-128}"

[ -f "$TESTCASES" ] || { echo "[testset] missing $TESTCASES" >&2; exit 1; }

if [ "$MODE" = "host" ]; then
  MODEL_DIR="${3:-/workspace/dbg/model_fixnorm}"
  BIN_DIR="${4:-/workspace/build_x86dbg}"
  CFG_JSON="${CFG_JSON:-$MODEL_DIR/cfg_ar.json}"
  CFG_NAME="$(basename "$CFG_JSON")"
elif [ "$MODE" = "device" ]; then
  SSH_TARGET="${SSH_TARGET:-}"
  SSH_PORT="${SSH_PORT:-20022}"
  DEV_DIR="${DEV_DIR:-/data/local/tmp/qwen35_mtp}"
  ADB_SERIAL="${3:-}"
  CFG_JSON="${CFG_JSON:-cfg_ar.json}"
  CFG_NAME="$(basename "$CFG_JSON")"
else
  echo "[testset] unknown mode '$MODE' (use: host | device)" >&2
  exit 1
fi

RESULTS="${RESULTS:-$MNN_ROOT/scripts/testset/results/$MODE-${CFG_NAME%.json}-$(date +%H%M%S)}"
mkdir -p "$RESULTS"

run_remote() {  # run_remote <shell command string>
  if [ "$MODE" = "device" ]; then
    local s=""
    [ -n "$ADB_SERIAL" ] && s="-s $ADB_SERIAL"
    if [ -n "$SSH_TARGET" ]; then
      ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "adb $s shell '$1'"
    else
      adb $s shell "$1"
    fi
  else
    bash -c "$1"
  fi
}

push_to_dev() {  # push_to_dev <local file> <device path>
  local s=""
  [ -n "${ADB_SERIAL:-}" ] && s="-s $ADB_SERIAL"
  if [ -n "$SSH_TARGET" ]; then
    scp -q -P "$SSH_PORT" "$1" "$SSH_TARGET:/tmp/_push_$(basename "$1")"
    ssh -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "adb $s push /tmp/_push_$(basename "$1") $2 >/dev/null && rm -f /tmp/_push_$(basename "$1")"
  else
    adb $s push "$1" "$2" >/dev/null
  fi
}

# Strip harness noise from llm_demo stdout; everything up to the ##### stats block
# is generated text.
extract_text() {  # extract_text <raw stdout file> <out file>
  awk '/^config path is/ {next}
       /^The device supports/ {next}
       /^Prepare for tuning/ {next}
       /^prompt file is/ {next}
       /cost time:/ {next}
       /^#{15,}/ {exit}
       {print}' "$1" > "$2"
}

# Read the ##### stats block into globals: CASE_PTOK CASE_DTOK CASE_PSPEED
# CASE_DSPEED CASE_VISION.
parse_stats() {  # parse_stats <raw stdout file>
  CASE_PTOK=$(sed -n 's/^prompt tokens num = //p' "$1" | head -1)
  CASE_DTOK=$(sed -n 's/^decode tokens num = //p' "$1" | head -1)
  CASE_PSPEED=$(sed -n 's/^prefill speed = //p' "$1" | head -1)
  CASE_DSPEED=$(sed -n 's/^ decode speed = //p' "$1" | head -1)
  CASE_VISION=$(sed -n 's/^ vision time = //p' "$1" | head -1)
}

# On-device case runner + resource sampler, pushed once. Runs llm_demo in the
# background, samples peak RSS (kB) and max process CPU% every 0.3 s until it
# exits, and writes "<peak_rss_kb> <max_cpu_pct>" to the result file.
write_device_runner() {
  cat > /tmp/testset_run_case.sh <<'EOF'
#!/bin/sh
# run_case.sh <cfg> <prompt_file> <max_tokens> <raw_out> <res_out>
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir" || exit 1
cfg=$1; prompt=$2; maxtok=$3; raw=$4; res=$5
export LD_LIBRARY_PATH=.
# DSP skeleton search path for the hexagon backend; harmless for CPU-only configs.
export ADSP_LIBRARY_PATH="$dir/fixedlibs;$dir;/vendor/lib/rfsa/adsp;/dsp"
./llm_demo "$cfg" "$prompt" "$maxtok" > "$raw" 2>&1 &
pid=$!
prev=0; last=0; peak=0; maxcpu=0
while [ -d "/proc/$pid" ]; do
  rss=$(awk '/VmRSS/{print $2}' "/proc/$pid/status" 2>/dev/null)
  [ -n "$rss" ] && [ "$rss" -gt "$peak" ] && peak=$rss
  t=$(awk '{print $14+$15}' "/proc/$pid/stat" 2>/dev/null)
  now=$(date +%s%N)
  if [ "$prev" -gt 0 ] && [ -n "$t" ] && [ "$now" -gt "$last" ]; then
    dt=$(( t - prev ))
    ds=$(( (now - last) / 100000000 ))   # tenths of a second
    # CPU% = dt ticks / (ds*0.1s * 100 ticks/s) * 100 = dt*10/ds (may exceed 100)
    [ "$ds" -gt 0 ] && c=$(( dt * 10 / ds )) && [ "$c" -gt "$maxcpu" ] && maxcpu=$c
  fi
  prev=${t:-0}; last=$now
  sleep 0.3
done
echo "$peak $maxcpu" > "$res"
EOF
  push_to_dev /tmp/testset_run_case.sh "$DEV_DIR/run_case.sh"
  run_remote "chmod +x $DEV_DIR/run_case.sh"
}

SUMMARY="$RESULTS/summary.tsv"
printf 'id\tmodality\timage\tprompt_tokens\tdecode_tokens\tprefill_tok_s\tdecode_tok_s\tvision_s\tpeak_rss_kb\tcpu_pct\n' > "$SUMMARY"

CASE_COUNT=0
# Parse with the unit separator instead of tab: tab is IFS whitespace, so plain
# "read" would collapse consecutive tabs and lose empty image fields.
while IFS=$'\x1f' read -r id modality image prompt; do
  case "$id" in ''|'#'*) continue ;; esac
  CASE_COUNT=$((CASE_COUNT+1))
  echo "[testset] [$CASE_COUNT] $id ($modality)"

  PEAKRSS=-; PEAKCPU=-
  if [ "$MODE" = "host" ]; then
    IMG=""
    if [ -n "$image" ]; then
      IMG="${IMAGE_DIR:-$MNN_ROOT/resource/images}/$image"
      [ -f "$IMG" ] || { echo "[testset] image missing: $IMG" >&2; exit 1; }
    fi
    # Image cases carry the <img> tag (Omni multimodal regex format).
    if [ -n "$image" ]; then
      printf '<img>%s</img>%s\n' "$IMG" "$prompt" > "$RESULTS/$id.prompt"
    else
      printf '%s\n' "$prompt" > "$RESULTS/$id.prompt"
    fi
    ( cd "$MODEL_DIR" && LD_LIBRARY_PATH="$BIN_DIR" "$BIN_DIR/llm_demo" "$CFG_NAME" "$RESULTS/$id.prompt" "$MAX_TOKENS" \
        > "$RESULTS/$id.raw" 2>&1 )
  else
    # One-time staging: runner, testcases, images.
    if [ ! -f /tmp/.testset_dev_staged ]; then
      write_device_runner
      push_to_dev "$TESTCASES" "$DEV_DIR/testcases.tsv"
      local_imgs=""
      awk -F'\t' '$2=="image" && $3!="" {print $3}' "$TESTCASES" | sort -u | while read -r img; do
        cp "$MNN_ROOT/resource/images/$img" "/tmp/testset_img_$img"
        push_to_dev "/tmp/testset_img_$img" "$DEV_DIR/images/$img"
        rm -f "/tmp/testset_img_$img"
      done
      touch /tmp/.testset_dev_staged
    fi
    # Generate the prompt file on-device (image cases carry the <img> tag).
    if [ -n "$image" ]; then
      run_remote "printf '<img>%s</img>%s\n' '$DEV_DIR/images/$image' '$prompt' > $DEV_DIR/$id.prompt"
    else
      run_remote "printf '%s\n' '$prompt' > $DEV_DIR/$id.prompt"
    fi
    run_remote "sh $DEV_DIR/run_case.sh $CFG_NAME $DEV_DIR/$id.prompt $MAX_TOKENS $DEV_DIR/$id.raw $DEV_DIR/$id.res"
    run_remote "cat $DEV_DIR/$id.raw" > "$RESULTS/$id.raw" 2>/dev/null || true
    PEAKCPU=$(run_remote "cat $DEV_DIR/$id.res 2>/dev/null" | awk '{print $2}')
    PEAKRSS=$(run_remote "cat $DEV_DIR/$id.res 2>/dev/null" | awk '{print $1}')
  fi

  parse_stats "$RESULTS/$id.raw"
  extract_text "$RESULTS/$id.raw" "$RESULTS/$id.txt"
  : "${CASE_PTOK:=0}"; : "${CASE_DTOK:=0}"; : "${CASE_PSPEED:=0}"; : "${CASE_DSPEED:=0}"; : "${CASE_VISION:=0}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$id" "$modality" "$image" "$CASE_PTOK" "$CASE_DTOK" "$CASE_PSPEED" "$CASE_DSPEED" "$CASE_VISION" \
    "$PEAKRSS" "$PEAKCPU" >> "$SUMMARY"
  echo "  prefill ${CASE_PSPEED}, decode ${CASE_DSPEED}, rss ${PEAKRSS} kB, cpu ${PEAKCPU}%"
  echo "  output: $(head -c 120 "$RESULTS/$id.txt" | tr '\n' ' ')"
done < <(awk -F'\t' '{printf "%s\x1f%s\x1f%s\x1f%s\n", $1, $2, $3, $4}' "$TESTCASES")

echo "[testset] done: $CASE_COUNT cases -> $RESULTS (summary.tsv, <id>.txt per case)"
