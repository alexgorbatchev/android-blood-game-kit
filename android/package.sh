#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.blood/bin:$PATH"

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

blood build pile3d_android.main --release --emit cdylib --target android-arm64 -o "$work/libpile3d.so"
"$llvm/llvm-strip" -o "$work/lib/$abi/libpile3d.so" "$work/libpile3d.so"

"$tools/aapt2" compile --dir android/res -o "$work/resources.zip"
"$tools/aapt2" link \
    -I "$jar" \
    --manifest android/AndroidManifest.xml \
    --version-code 1 \
    --version-name "0.1.0" \
    -o "$work/app.apk" \
    "$work/resources.zip"

(cd "$work" && zip -q -0 -r app.apk lib)

apk="dist/blood-android-pile-3d-$abi.apk"
"$tools/zipalign" -f -P 16 4 "$work/app.apk" "$apk"

if [[ -n "${RELEASE_KEYSTORE:-}" ]]; then
    key="$RELEASE_KEYSTORE"
else
    key=".state/debug.keystore"
    if [[ ! -f "$key" ]]; then
        keytool -genkeypair -keystore "$key" -storepass android -keypass android \
            -alias androiddebugkey -dname "CN=Android Debug" -keyalg RSA -validity 10000
    fi
fi
export KEYSTORE_PASS="${RELEASE_KEYSTORE_PASS:-android}"
"$tools/apksigner" sign --v4-signing-enabled false --ks "$key" --ks-pass env:KEYSTORE_PASS "$apk"
"$tools/apksigner" verify "$apk"
echo "Built $apk ($(du -h "$apk" | cut -f1))"
