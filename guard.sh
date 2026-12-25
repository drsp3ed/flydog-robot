#!/usr/bin/env bash
# Hands the real motors over to guard V3, and back again. Run in the ROBOT CONTAINER.
#
#   bash guard.sh start     stop the stock motor program, start the guard   (ROBOT MOVES)
#   bash guard.sh home      stand in the home posture; needed once          (ROBOT MOVES)
#   bash guard.sh status    is the guard healthy, homed, disarmed?
#   bash guard.sh stop      stop walking now; the guard keeps running
#   bash guard.sh restore   stop the guard, start the stock program again   (ROBOT MOVES)
#
# For start, home and restore: hold the robot so that its feet are free.
# Follows the teammate's guarded_receiver_trial.sh, which starts guard V2.
set -eo pipefail
# docker exec opens a root shell, but the robot's Python packages are in /home/ubuntu.
export PYTHONUSERBASE=/home/ubuntu/.local
export PYTHONDONTWRITEBYTECODE=1
source /opt/ros/noetic/setup.bash
source /home/ubuntu/puppypi/devel/setup.bash
cd "$(dirname "$(readlink -f "$0")")"
guard=guarded_motor_receiver_v3.py
node=/puppy_control_guarded
stock=/home/ubuntu/puppypi/src/puppy_control/scripts/puppy.py

running() {     # is this exact ROS node registered? Fails loudly if ROS is not reachable.
    local nodes
    nodes=$(timeout 8s rosnode list) || { echo 'ROS does not answer. Nothing was changed.' >&2; exit 1; }
    grep -qx "$1" <<<"$nodes"
}

wait_until_motors_are_free() {
    for attempt in {1..50}; do
        if python3 "$guard" --check-owners >/dev/null; then return 0; fi
        sleep .1
    done
    echo 'A motor program is still running, so no second one was started:' >&2
    python3 "$guard" --check-owners >&2 || true
    exit 1
}

need_guard() {
    if ! running "$node"; then echo 'The guard is not running.' >&2; exit 1; fi
}

case "${1:-}" in
    start)
        # Check everything first: do not stop a working program if ours cannot start.
        test -f "$stock"
        check=$(mktemp /tmp/guard_check.XXXXXX)
        if ! python3 "$guard" --check-dependencies >"$check" 2>&1 \
                || ! python3 "$guard" --audit-source "$stock" >"$check" 2>&1; then
            cat "$check" >&2
            echo 'The guard cannot start. Nothing was changed.' >&2
            exit 1
        fi
        if running "$node"; then
            echo 'A guard is already running. Use status, or restore first.' >&2
            exit 1
        fi
        if running /puppy_control; then
            timeout 8s rosservice call /puppy_control/set_running 'data: false'
            timeout 8s rosnode kill /puppy_control
        fi
        wait_until_motors_are_free
        log=$(mktemp "$PWD/guard_log.XXXXXX")
        nohup python3 -u "$guard" --live >"$log" 2>&1 </dev/null &
        pid=$!
        echo "Guard started, log: $log"
        for attempt in {1..20}; do
            if ! kill -0 "$pid" 2>/dev/null; then
                cat "$log" >&2
                echo 'The guard stopped by itself. Use restore to get the stock program back.' >&2
                exit 1
            fi
            if timeout 4s rosservice call "$node/status" '{}' 2>/dev/null; then
                echo 'Guard is ready. Next: bash guard.sh home'
                exit 0
            fi
            sleep .5
        done
        tail -n 35 "$log" >&2
        echo 'The guard does not answer. Use restore to get the stock program back.' >&2
        exit 1
        ;;
    home)
        need_guard
        timeout 15s rosservice call "$node/go_home" '{}'
        timeout 5s rosservice call "$node/status" '{}'
        ;;
    status)
        need_guard
        timeout 5s rosservice call "$node/status" '{}'
        ;;
    stop)
        # Straight to the point: no other checks before this call.
        timeout 5s rosservice call "$node/arm" 'data: false'
        ;;
    restore)
        test -f "$stock"
        if running /puppy_control; then
            echo 'The stock motor program is already running.' >&2
            exit 1
        fi
        if running "$node"; then
            # The guard also stops the robot when it is closed, so go on without an answer.
            timeout 5s rosservice call "$node/arm" 'data: false' || echo 'No answer; closing it.' >&2
            timeout 8s rosnode kill "$node"
        fi
        wait_until_motors_are_free
        log=$(mktemp "$PWD/stock_log.XXXXXX")
        nohup python3 -u "$stock" __name:=puppy_control \
            _joint_state_pub_topic:=false _joint_state_controller_pub_topic:=true \
            >"$log" 2>&1 </dev/null &
        echo "Stock motor program started again, log: $log"
        ;;
    *)
        sed -n '2,11p' "$0" >&2
        exit 2
        ;;
esac
