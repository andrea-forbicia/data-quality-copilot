#!/bin/sh
# Get qwen4:35b-iq2s, which is not in the Ollama registry (D64).
#
#   scripts/qwen4.sh download   download the two files (25.5 GB) and verify them
#   scripts/qwen4.sh create     create the model in Ollama from those files
#
# `create` does nothing if Ollama already has the model. It runs on the host and
# in the ollama-model service of Docker Compose, so it is plain sh.
set -eu

MODEL=qwen4:35b-iq2s
# A fixed commit of the repository: the files cannot change under the checksums.
REVISION=e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda
URL=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REVISION/UD-IQ2_S

cd "${QWEN4_DIR:-$(dirname "$0")/../models/qwen4}"

# verified CHECKSUM FILE
verified() {
    [ -f "$2" ] && echo "$1  $2" | sha256sum -c - >/dev/null 2>&1
}

download() {
    while read -r checksum name; do
        if [ ! -f "$name" ]; then
            # Into .part, resumed after an interruption, renamed only when verified.
            # A complete .part is checked first: the server refuses to resume it.
            if ! verified "$checksum" "$name.part"; then
                echo "Downloading $name"
                curl --fail --location --retry 5 --continue-at - \
                    --output "$name.part" "$URL/$name"
                echo "Verifying $name"
                if ! verified "$checksum" "$name.part"; then
                    rm -f "$name.part"
                    echo "$name: wrong checksum, deleted. Run the command again." >&2
                    exit 1
                fi
            fi
            mv "$name.part" "$name"
        fi
        echo "$name: ready"
    done < SHA256SUMS
}

create() {
    if ollama show "$MODEL" >/dev/null 2>&1; then
        echo "$MODEL: already in Ollama"
        return
    fi
    while read -r _ name; do
        if [ ! -f "$name" ]; then
            echo "$MODEL is not in Ollama and models/qwen4/$name is missing: run 'make qwen4-download' first." >&2
            exit 1
        fi
    done < SHA256SUMS
    ollama create "$MODEL" -f Modelfile
}

case "${1:-}" in
    download) download ;;
    create) create ;;
    *) echo "usage: $0 download|create" >&2; exit 2 ;;
esac
