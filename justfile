set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

setup:
    blood pkg fetch

check:
    blood check

test: test-host
    blood test pkg/game_core/ pkg/game_render/ pkg/game_audio/ pkg/game_hud/ pkg/game_platform/ pkg/game_water/

test-host:
    mkdir -p .tmp
    cmp pkg/game_android/android/host/render_levels.h pkg/game_mac/mac/render_levels.h
    cmp pkg/game_android/android/host/sky_noise.h pkg/game_mac/mac/sky_noise.h
    cc -std=c11 -Wall -Wextra -Werror -o .tmp/render_load_test scripts/tests/render_load_test.c -lm
    .tmp/render_load_test
    cc -std=c11 -Wall -Wextra -Werror -o .tmp/pbr_mips_test scripts/tests/pbr_mips_test.c -lm
    .tmp/pbr_mips_test

screenshots game="pile3d":
    blood run {{game}}_headless.main --release

screenshots-showcase:
    blood run showcase_headless.main --release

shaders:
    bash scripts/compile-shaders.sh

run game="pile3d":
    blood run {{game}}_mac.main --release

build game="pile3d":
    bash android/package.sh "{{game}}"

release notes game="pile3d":
    bin/blood-game-kit release "{{notes}}" "{{game}}"

install game="pile3d" serial="":
    #!/usr/bin/env bash
    set -euo pipefail
    bash android/package.sh "{{game}}"
    env_file="examples/{{game}}_android/android.env"
    if [[ -f "{{game}}" ]]; then
        env_file="{{game}}"
    fi
    # shellcheck source=/dev/null
    source "$env_file"
    out_name="${APP_OUT_NAME:-${APP_LIB}}"
    apk="dist/${out_name}-arm64-v8a.apk"
    args=()
    if [[ -n "{{serial}}" ]]; then
        args=(-s "{{serial}}")
    fi
    adb "${args[@]}" install -r "$apk"
    adb "${args[@]}" shell am start -W -n "${APP_PACKAGE}/android.app.NativeActivity"

new-game name label="":
    bash scripts/new-game.sh "{{name}}" "{{label}}"

install-cli:
    mkdir -p "$HOME/.local/bin" "$HOME/.local/share/blood-game-kit"
    ln -sf "$PWD/bin/blood-game-kit" "$HOME/.local/bin/blood-game-kit"
    ln -sfn "$PWD/android/assets" "$HOME/.local/share/blood-game-kit/assets"
    @echo "Installed blood-game-kit -> $HOME/.local/bin/blood-game-kit"

clean:
    rm -rf .tmp dist
