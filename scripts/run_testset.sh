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
#   CASE_SKIP  skip the first N cases (resume an interrupted run into the same
#              RESULTS dir; the summary is then appended, not truncated)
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
CASE_SKIP="${CASE_SKIP:-0}"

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
  ADB_SERIAL="${3:-${ADB_SERIAL:-}}"
  CFG_JSON="${CFG_JSON:-cfg_ar.json}"
  CFG_NAME="$(basename "$CFG_JSON")"
else
  echo "[testset] unknown mode '$MODE' (use: host | device)" >&2
  exit 1
fi

RESULTS="${RESULTS:-$MNN_ROOT/scripts/testset/results/$MODE-${CFG_NAME%.json}-$(date +%H%M%S)}"
mkdir -p "$RESULTS"

# SSH connection multiplexing: one TCP connection for all ssh/scp calls, otherwise
# the per-case round trips trip the workstation sshd rate limit (connection reset).
SSH_MUX_DIR="${SSH_MUX_DIR:-/tmp}"
SSH_MUX_OPTS=(-o ControlMaster=auto -o ControlPath="$SSH_MUX_DIR/ssh-mux-%r@%h-%p" -o ControlPersist=900)

# ssh/scp wrapper with retry: the workstation sshd rate-limits bursts of
# connections ("connection reset" / "lost connection"); a 45 s backoff clears it.
ssh_retry() {  # ssh_retry <ssh args...>
  local i
  for i in 1 2 3 4 5; do
    if ssh "$@"; then return 0; fi
    echo "[testset] ssh attempt $i failed, backoff 45s" >&2
    sleep 45
  done
  return 1
}

scp_retry() {  # scp_retry <scp args...>
  local i
  for i in 1 2 3 4 5; do
    if scp "$@"; then return 0; fi
    echo "[testset] scp attempt $i failed, backoff 45s" >&2
    sleep 45
  done
  return 1
}

run_remote() {  # run_remote <shell command string>
  if [ "$MODE" = "device" ]; then
    local s=""
    [ -n "$ADB_SERIAL" ] && s="-s $ADB_SERIAL"
    if [ -n "$SSH_TARGET" ]; then
      ssh_retry -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "adb $s shell '$1'"
    else
      adb $s shell "$1"
    fi
  else
    bash -c "$1"
  fi
}

push_tar_to_dev() {  # push_tar_to_dev <local dir> <remote staging dir>
  # One tar + one scp + one adb push for many files: per-file round trips trip
  # the workstation sshd rate limit (connection reset mid-run).
  local src="$1" dst="$2" s=""
  [ -n "$ADB_SERIAL" ] && s="-s $ADB_SERIAL"
  tar czf /tmp/_testset_stage.tgz -C "$src" .
  scp_retry -q -P "$SSH_PORT" /tmp/_testset_stage.tgz "$SSH_TARGET:/tmp/_testset_stage.tgz"
  ssh_retry -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" \
    "adb $s push /tmp/_testset_stage.tgz $dst/_stage.tgz >/dev/null && adb $s shell 'mkdir -p $dst && cd $dst && tar xzf _stage.tgz && rm _stage.tgz' && rm -f /tmp/_testset_stage.tgz"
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

# On-device case runner + resource sampler, staged once. Runs llm_demo in the
# background, samples peak RSS (kB) and max process CPU% every 0.3 s until it
# exits, then emits the raw output and "<peak_rss_kb> <max_cpu_pct>" separated
# by a marker so one adb shell call per case carries everything back.
write_device_runner() {
  cat > /tmp/testset_run_case.sh <<'EOF'
#!/bin/sh
# run_case.sh <cfg> <prompt_file> <max_tokens>
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir" || exit 1
cfg=$1; prompt=$2; maxtok=$3
raw=$dir/_case_out.raw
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
cat "$raw"
echo "===MNN_CASE_RES==="
echo "$peak $maxcpu"
rm -f "$raw"
EOF
}

SUMMARY="$RESULTS/summary.tsv"
if [ "$CASE_SKIP" -gt 0 ] && [ -f "$SUMMARY" ]; then
  echo "[testset] resuming: appending to existing $SUMMARY"
else
  printf 'id\tmodality\timage\tprompt_tokens\tdecode_tokens\tprefill_tok_s\tdecode_tok_s\tvision_s\tpeak_rss_kb\tcpu_pct\n' > "$SUMMARY"
fi

CASE_COUNT=0
CASE_IDX=0
# Parse with the unit separator instead of tab: tab is IFS whitespace, so plain
# "read" would collapse consecutive tabs and lose empty image fields.
# Loop input on fd3: child commands (ssh/llm_demo) would otherwise consume and
# exhaust the loop's stdin.
while IFS=$'\x1f' read -r id modality image prompt <&3; do
  case "$id" in ''|'#'*) continue ;; esac
  CASE_IDX=$((CASE_IDX+1))
  [ "$CASE_IDX" -le "$CASE_SKIP" ] && continue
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
    # One-time staging: runner + testcases + images in a single tar transfer.
    if [ ! -f /tmp/.testset_dev_staged ]; then
      write_device_runner
      stage="$(mktemp -d /tmp/testset_stage.XXXXXX)"
      cp /tmp/testset_run_case.sh "$stage/run_case.sh"
      cp "$TESTCASES" "$stage/testcases.tsv"
      mkdir -p "$stage/images"
      awk -F'\t' '$2=="image" && $3!="" {print $3}' "$TESTCASES" | sort -u | while read -r img; do
        cp "$MNN_ROOT/resource/images/$img" "$stage/images/$img"
      done
      push_tar_to_dev "$stage" "$DEV_DIR"
      rm -rf "$stage"
      touch /tmp/.testset_dev_staged
    fi
    # Generate the prompt file locally; one scp + one ssh (push + run) per case
    # keeps ssh connection count low (sshd rate limit).
    if [ -n "$image" ]; then
      printf '<img>%s</img>%s\n' "$DEV_DIR/images/$image" "$prompt" > "$RESULTS/$id.prompt"
    else
      printf '%s\n' "$prompt" > "$RESULTS/$id.prompt"
    fi
    scp_retry -q -P "$SSH_PORT" "$RESULTS/$id.prompt" "$SSH_TARGET:/tmp/_prompt_$id"
    ssh_retry -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" \
      "adb ${ADB_SERIAL:+-s $ADB_SERIAL} push /tmp/_prompt_$id $DEV_DIR/$id.prompt >/dev/null && adb ${ADB_SERIAL:+-s $ADB_SERIAL} shell 'sh $DEV_DIR/run_case.sh $CFG_NAME $DEV_DIR/$id.prompt $MAX_TOKENS'" \
      > /tmp/_case_stream.txt 2>/dev/null
    ssh_retry -o BatchMode=yes -p "$SSH_PORT" "$SSH_TARGET" "rm -f /tmp/_prompt_$id" 2>/dev/null || true
    awk 'BEGIN{m=0} /^===MNN_CASE_RES===/{m=1;next} m==0{print}' /tmp/_case_stream.txt > "$RESULTS/$id.raw"
    read -r PEAKRSS PEAKCPU < <(awk 'BEGIN{m=0} /^===MNN_CASE_RES===/{m=1;next} m==1{print; exit}' /tmp/_case_stream.txt)
  fi

  parse_stats "$RESULTS/$id.raw"
  extract_text "$RESULTS/$id.raw" "$RESULTS/$id.txt"
  : "${CASE_PTOK:=0}"; : "${CASE_DTOK:=0}"; : "${CASE_PSPEED:=0}"; : "${CASE_DSPEED:=0}"; : "${CASE_VISION:=0}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$id" "$modality" "$image" "$CASE_PTOK" "$CASE_DTOK" "$CASE_PSPEED" "$CASE_DSPEED" "$CASE_VISION" \
    "$PEAKRSS" "$PEAKCPU" >> "$SUMMARY"
  echo "  prefill ${CASE_PSPEED}, decode ${CASE_DSPEED}, rss ${PEAKRSS} kB, cpu ${PEAKCPU}%"
  echo "  output: $(head -c 120 "$RESULTS/$id.txt" | tr '\n' ' ')"
done 3< <(awk -F'\t' '{printf "%s\x1f%s\x1f%s\x1f%s\n", $1, $2, $3, $4}' "$TESTCASES")

echo "[testset] done: $CASE_COUNT cases -> $RESULTS (summary.tsv, <id>.txt per case)"
