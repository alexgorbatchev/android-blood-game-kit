#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.blood/bin:$PATH"

target="${1:-pile3d}"
if [[ -f "$target" ]]; then
    env_file="$target"
elif [[ -f "examples/${target}_android/android.env" ]]; then
    env_file="examples/${target}_android/android.env"
else
    echo "error: cannot find Android app config for '$target' (tried '$target' and 'examples/${target}_android/android.env')" >&2
    exit 1
fi

# shellcheck source=/dev/null
source "$env_file"

: "${APP_ENTRY:?APP_ENTRY is required in $env_file}"
: "${APP_LIB:?APP_LIB is required in $env_file}"
: "${APP_PACKAGE:?APP_PACKAGE is required in $env_file}"
: "${APP_LABEL:?APP_LABEL is required in $env_file}"
APP_VERSION="${APP_VERSION:-0.1.0}"
APP_VERSION_CODE="${APP_VERSION_CODE:-1}"
APP_OUT_NAME="${APP_OUT_NAME:-${APP_LIB}}"
APP_THEME="${APP_THEME:-@style/GameKit}"
APP_RES_DIR="${APP_RES_DIR:-android/res}"
APP_ASSETS_DIR="${APP_ASSETS_DIR:-android/assets}"
APP_MANIFEST="${APP_MANIFEST:-}"

latest() {
    local d
    d=$(ls -1v "$1" | tail -n 1)
    echo "$1/$d"
}

ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
if [[ ! -d "$ANDROID_HOME" && -d "$HOME/Android/Sdk" ]]; then
    ANDROID_HOME="$HOME/Android/Sdk"
fi
export ANDROID_HOME
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$(latest "$ANDROID_HOME/ndk")}"

tools=$(latest "$ANDROID_HOME/build-tools")
jar=$(latest "$ANDROID_HOME/platforms")/android.jar
llvm="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$(uname -s | tr A-Z a-z)-x86_64/bin"

abi="arm64-v8a"
mkdir -p .tmp dist .state
work=$(mktemp -d "$PWD/.tmp/apk.XXXXXX")
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/lib/$abi"

blood build "$APP_ENTRY" --release --emit cdylib --target android-arm64 -o "$work/lib${APP_LIB}.so"
"$llvm/llvm-strip" -o "$work/lib/$abi/lib${APP_LIB}.so" "$work/lib${APP_LIB}.so"

if [[ -n "$APP_MANIFEST" ]]; then
    manifest="$APP_MANIFEST"
else
    manifest="$work/AndroidManifest.xml"
    python3 - "$manifest" "$APP_PACKAGE" "$APP_LABEL" "$APP_LIB" "$APP_THEME" <<'PY'
import pathlib, sys
from xml.sax.saxutils import escape

out, pkg, label, lib, theme = sys.argv[1:6]
tmpl = pathlib.Path("android/AndroidManifest.xml.tmpl").read_text(encoding="utf-8")
rendered = (
    tmpl.replace("@APP_PACKAGE@", escape(pkg, {'"': "&quot;"}))
        .replace("@APP_LABEL@", escape(label, {'"': "&quot;"}))
        .replace("@APP_LIB@", escape(lib, {'"': "&quot;"}))
        .replace("@APP_THEME@", escape(theme, {'"': "&quot;"}))
)
pathlib.Path(out).write_text(rendered, encoding="utf-8")
PY
fi

"$tools/aapt2" compile --dir "$APP_RES_DIR" -o "$work/resources.zip"
link_args=(
    -I "$jar"
    --manifest "$manifest"
    --version-code "$APP_VERSION_CODE"
    --version-name "$APP_VERSION"
    -o "$work/app.apk"
)
if [[ -d "$APP_ASSETS_DIR" ]]; then
    link_args+=(-A "$APP_ASSETS_DIR")
fi
"$tools/aapt2" link "${link_args[@]}" "$work/resources.zip"

(cd "$work" && zip -q -0 -r app.apk lib)

apk="dist/${APP_OUT_NAME}-${abi}.apk"
"$tools/zipalign" -f -P 16 4 "$work/app.apk" "$apk"

sign_args=(--v4-signing-enabled false)
if [[ -n "${RELEASE_KEYSTORE:-}" ]]; then
    key="$RELEASE_KEYSTORE"
    if [[ -n "${RELEASE_KEY_ALIAS:-}" ]]; then
        sign_args+=(--ks-key-alias "$RELEASE_KEY_ALIAS")
    fi
else
    key=".state/debug.keystore"
    if [[ ! -f "$key" ]]; then
        keytool -genkeypair -keystore "$key" -storepass android -keypass android \
            -alias androiddebugkey -dname "CN=Android Debug" -keyalg RSA -validity 10000
    fi
fi
export KEYSTORE_PASS="${RELEASE_KEYSTORE_PASS:-android}"
"$tools/apksigner" sign "${sign_args[@]}" --ks "$key" --ks-pass env:KEYSTORE_PASS "$apk"
"$tools/apksigner" verify "$apk"
echo "Built $apk ($(du -h "$apk" | cut -f1))"
