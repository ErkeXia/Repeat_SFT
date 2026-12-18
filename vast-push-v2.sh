#!/usr/bin/env bash
# Windows Git Bash or Hyperstack. Default action only measures, never transfers.
# bash vast-push-v2.sh [check|start|status] [A100|5090|all]
set -euo pipefail
umask 077
mode=${1:-check}
which_gpu=${2:-all}
case "$mode" in
    start|check|status) ;;
    *) echo 'Usage: bash vast-push-v2.sh [check|start|status] [A100|5090|all]' >&2; exit 2 ;;
esac
case "$which_gpu" in
    a100|A100) which_gpu=A100 ;;
    5090|all) ;;
    *) echo 'Targets: A100, 5090, all' >&2; exit 2 ;;
esac
root=/data/repeat_sft
key=$HOME/.ssh/vast_rsync

# Only the launcher travels via the PC. Both workers and all source data stay on Hyperstack.
if [[ ${3:-} != --sender && ( $OSTYPE == msys* || $OSTYPE == cygwin* ||
      ( ! -d $root && ! -f $key ) ) ]]; then
    exec ssh -T -a -o ClearAllForwardings=yes -o RemoteCommand=none \
        -o ConnectTimeout=30 -o ConnectionAttempts=3 -o ServerAliveInterval=15 \
        hyperstack "bash -s -- $mode $which_gpu --sender" < "$0"
fi

dataset=artifacts/math500-level5-v1
runs=runs/structure-fps-320x30-s42
extra=structure-fps-endoftext-320x30-s42
# The exact requested source wins. Fall back to runs/ only if the root entry is absent.
if [[ $mode != status && $which_gpu != 5090 ]]; then
    if [[ ! -e "$root/$extra" && ! -L "$root/$extra" && -d "$root/runs/$extra" ]]; then
        extra=runs/$extra
    elif [[ -d "$root/$extra" && -d "$root/runs/$extra" ]]; then
        echo "发现两个同名目录，按指定的根目录选择 $root/$extra"
    fi
    printf '新增目录 %s/%s/\n' "$root" "$extra"
fi
export root key dataset

pretty_bytes() {
    awk -v b="$1" 'BEGIN {
        if (b >= 1073741824) printf "%.3f GiB", b/1073741824
        else if (b >= 1048576) printf "%.2f MiB", b/1048576
        else if (b >= 1024) printf "%.2f KiB", b/1024
        else printf "%d B", b
    }'
}

show_log() {
    local log=$1
    if [[ ! -f $log ]]; then echo "尚无任务记录 $log"; return; fi
    if flock -n "$log.lock" true; then
        echo "已退出，请看末尾的 DONE 或 FAILED 标记。"
    else
        echo "后台运行中"
    fi
    tail -c 16384 "$log" | tr '\r' '\n' | sed '/^[[:space:]]*$/d' | tail -n 12
    printf '\n'
}

# Every rsync session, including a retry, checks the Vast container ID first.
# /data itself may be a link to /workspace/data. Do not create or replace that link.
sync_tree() {
    local rel=$1 phase=$2 preview count rc report guard
    printf '[%s] %s  %s/%s/\n' "$(date -Is)" "$phase" "$root" "$rel"
    if [[ ! -d "$root/$rel" || -L "$root/$rel" ]]; then
        echo "源目录不存在或为软链接，请检查 $root/$rel" >&2
        return 2
    fi
    # Paths below are fixed script constants, never taken from command-line input.
    guard="expected=$id; base=$root; branch=${rel%%/*}; path=$root/$rel; "
    guard+='actual=${CONTAINER_ID:-${VAST_CONTAINERLABEL:-$(hostname)}};
      case "$actual" in "$expected"|"C.$expected"|"c.$expected") ;;
        *) echo "Wrong Vast instance: $actual, expected $expected" >&2; exit 41 ;; esac;
      test -d /data && test -w /data || { echo "Check Vast /data" >&2; exit 42; };
      parent=/data;
      for dir in "$base" "$base/$branch" "$path"; do
        if test -L "$dir" || { test -e "$dir" && ! test -d "$dir"; }; then
            echo "Unsafe destination: $dir" >&2; exit 43;
        fi;
        if test -d "$dir"; then parent=$dir; fi;
      done;
      test -w "$parent" || { echo "Not writable: $parent" >&2; exit 44; };
      command -v rsync >/dev/null || { echo "Missing rsync on Vast" >&2; exit 45; };
      '
    local -a base=(rsync -rlR --omit-dir-times --no-inc-recursive --timeout=300
        --exclude='.rsync-partial/' --partial-dir=.rsync-partial -e "$transport")
    local -a pathargs=(-- "$rel/" "$peer:$root/")
    # rsync --stats measures logical size, even for already-present files.
    # Emit target filesystem identity on stderr, separate from the rsync protocol.
    local space='echo "AVAILABLE=$(df -B1 --output=avail "$parent" | tail -1)" >&2;
        echo "DEVICE=$(stat -Lc %d "$parent")" >&2; '
    if [[ $phase == plan ]]; then
        preview=$("${base[@]}" --rsync-path="$guard$space exec rsync" --ignore-existing -tn \
            --stats --no-human-readable "${pathargs[@]}" 2>&1) || {
            rc=$?; printf '%s\n' "$preview" >&2; return "$rc"
        }
        free=$(awk -F= '/^AVAILABLE=/{gsub(/[[:space:]]/, "", $2); print $2}' <<<"$preview")
        device=$(awk -F= '/^DEVICE=/{gsub(/[[:space:]]/, "", $2); print $2}' <<<"$preview")
        logical=$(awk '/^Total file size:/{gsub(/,/, "", $4); print $4}' <<<"$preview")
        bytes=$(awk '/^Total transferred file size:/{gsub(/,/, "", $5); print $5}' <<<"$preview")
        count=$(awk '/^Number of regular files transferred:/{print $NF}' <<<"$preview")
        if [[ ! $free =~ ^[0-9]+$ || ! $device =~ ^[0-9]+$ ||
              ! $logical =~ ^[0-9]+$ || ! $bytes =~ ^[0-9]+$ ]]; then
            printf '无法读取容量信息。\n%s\n' "$preview" >&2
            return 3
        fi
        printf '  源大小 %s，待传普通文件 %s 个，需补传 %s，目标磁盘 %s\n' \
            "$(pretty_bytes "$logical")" "${count:-?}" "$(pretty_bytes "$bytes")" "$device"
        return 0
    fi

    # Do not use --inplace, --delete or --partial alone. A partial must not
    # appear under its final filename when the next --ignore-existing run starts.
    "${base[@]}" --rsync-path="$guard exec rsync" -t --ignore-existing \
        --outbuf=L --info=progress2 -h --stats "${pathargs[@]}" || return $?

    # Read-only verification. Existing run files must never be updated.
    # Also detect same-name, different-content files in the shared test set.
    local -a verify=(-n --itemize-changes '--out-format=DIFF %i %n%L')
    if [[ $rel == "$dataset" ]]; then verify+=(-c); else verify+=(--ignore-existing); fi
    report=$("${base[@]}" --rsync-path="$guard exec rsync" "${verify[@]}" \
        "${pathargs[@]}") || return $?
    if grep -q '^DIFF ' <<<"$report"; then
        echo "复核发现缺失或不同项目，未覆盖已有文件。$rel" >&2
        printf '%s\n' "$report" | sed -n '1,20p' >&2
        return 5
    fi
    echo "OK $rel"
}

retry_tree() {
    local attempt rc=0
    for attempt in 1 2 3 4 5 6; do
        if sync_tree "$@"; then return 0; else rc=$?; fi
        echo "exit=$rc attempt=$attempt"
        if [[ $jobmode == check || $attempt == 6 ]]; then break; fi
        case "$rc" in
            10|12|30|35|255) echo '30 秒后重试'; sleep 30 ;;
            *) break ;;
        esac
    done
    return "$rc"
}

worker() {
    set -uo pipefail
    export LC_ALL=C
    local jobmode=$1 label=$2 id=$3 peer=root@$4 port=$5
    shift 5
    local transport rel rc failed='' free device logical bytes
    local total=0 pending=0 remaining minfree need
    local -A required=() available=()
    local -a cmd=(ssh -F /dev/null -a -T -S none -p "$port" -i "$key"
        -o BatchMode=yes -o IdentityAgent=none -o IdentitiesOnly=yes
        -o StrictHostKeyChecking=yes -o Compression=no -o ConnectTimeout=30
        -o ServerAliveInterval=20 -o ServerAliveCountMax=5)
    transport="${cmd[*]}"
    cd "$root" || return 1
    # Take the smallest free-space reading per filesystem. Count every destination
    # on that filesystem together, even if each job would fit individually.
    echo "$label  $peer  port $port"
    for rel in "$@"; do
        if ! retry_tree "$rel" plan; then
            echo "FAILED $label 预检失败，未开始传输。$rel" >&2
            return 1
        fi
        total=$((total + logical))
        pending=$((pending + bytes))
        required[$device]=$(("${required[$device]:-0}" + bytes))
        minfree=${available[$device]:-$free}
        available[$device]=$((free < minfree ? free : minfree))
    done
    printf '%s 合计  源大小 %s，需补传 %s (%s bytes)\n' "$label" \
        "$(pretty_bytes "$total")" "$(pretty_bytes "$pending")" "$pending"
    for device in "${!required[@]}"; do
        need=${required[$device]}
        free=${available[$device]}
        remaining=$((free - need))
        printf '  磁盘 %s  可用 %s，待写入 %s' "$device" "$(pretty_bytes "$free")" "$(pretty_bytes "$need")"
        if (( remaining < 0 )); then
            printf '，空间不足，缺少 %s\n' "$(pretty_bytes "$((-remaining))")"
            failed=space
        else
            printf '，预计传完剩余 %s\n' "$(pretty_bytes "$remaining")"
            if (( remaining < 2147483648 && need > 0 )); then
                echo '  注意，余量不足 2 GiB，目录开销和其他进程写入可能导致实际空间不够。'
            fi
        fi
    done
    if [[ -n $failed ]]; then echo "FAILED $label 空间不足，此目标未开始传输。"; return 4; fi
    echo "CHECK_OK $label"
    if [[ $jobmode == check ]]; then return 0; fi

    for rel in "$@"; do
        if retry_tree "$rel" copy; then continue; else rc=$?; fi
        echo "FAILED $rel exit=$rc"
        failed+=" $rel(exit=$rc)"
    done
    if [[ -n $failed ]]; then echo "FAILED $label$failed"; return 1; fi
    echo "DONE $label"
}

submit() (
    local label=$1 id=$2 log="$HOME/vast-push-v2-$1.log"
    printf '\n%s  Vast %s  %s\n' "$label" "$id" "$log"
    if [[ $mode == status ]]; then show_log "$log"; exit; fi
    if [[ $mode == check ]]; then worker check "$@"; exit $?; fi
    exec 8>>"$HOME/vast-push-$1.log.lock"
    if ! flock -n 8; then echo '旧版或新版任务仍在运行，未重复提交。'; exit 0; fi
    exec 9>>"$log.lock"
    if ! flock -n 9; then echo '该目标已有任务运行，未重复提交。'; exit 0; fi
    local -a low=(nice -n 19)
    if command -v ionice >/dev/null; then low+=(ionice -t -c 3); fi
    # FD 9 holds this destination's lock until the worker exits.
    nohup setsid "${low[@]}" bash -c "$(declare -f pretty_bytes sync_tree retry_tree worker)"$'\n''worker "$@"' \
        _ start "$@" </dev/null >"$log" 2>&1 &
    pid=$!
    disown "$pid" 2>/dev/null || true
    echo "已提交到 Hyperstack 后台，PID=$pid。预检全部通过后才会写入此目标。"
)

if [[ $mode != status ]]; then
    [[ -d $root && -r $key ]] || { echo "请检查 Hyperstack 上的 $root 和 $key" >&2; exit 1; }
    for tool in rsync ssh flock nohup setsid nice; do
        command -v "$tool" >/dev/null || { echo "Hyperstack 缺少 $tool" >&2; exit 1; }
    done
fi
result=0
if [[ $which_gpu == all || $which_gpu == A100 ]]; then
    submit A100 65995073 66.160.146.100 51966 "$dataset" "$runs" "$extra" || result=1
fi
if [[ $which_gpu == all || $which_gpu == 5090 ]]; then
    submit 5090 65846700 191.44.123.3 31249 "$dataset" || result=1
fi
exit "$result"
