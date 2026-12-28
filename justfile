set shell := ["bash", "-euo", "pipefail", "-c"]

export PATH := env_var("HOME") + "/.blood/bin:" + env_var("PATH")

default:
    @just --list

setup:
    blood pkg fetch

check:
    blood check

test:
    blood test pkg/game_core/ pkg/game_render/ pkg/game_audio/

shaders:
    bash scripts/compile-shaders.sh

run:
    blood run pile3d_mac.main --release

build:
    bash android/package.sh

install serial="":
    #!/usr/bin/env bash
    set -euo pipefail
    bash android/package.sh
    apk="dist/blood-android-pile-3d-arm64-v8a.apk"
    args=()
    if [[ -n "{{serial}}" ]]; then
        args=(-s "{{serial}}")
    fi
    adb "${args[@]}" install -r "$apk"
    adb "${args[@]}" shell am start -W -n io.github.alexgorbatchev.bloodpile3d/android.app.NativeActivity

clean:
    rm -rf .tmp dist
