#!/usr/bin/env bash
# fetch-chunked.sh URL OUTPUT
# The Insomnia login node drops single HTTP transfers after ~390 MB, and compute
# nodes have no internet. Fetch large files as 256 MB byte ranges instead.
set -euo pipefail
url=$1 out=$2
chunk=$((256 * 1024 * 1024))
size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
[[ -n $size && $size -gt 0 ]] || { echo "No content length for $url" >&2; exit 2; }
if [[ -f $out && $(stat -c %s "$out") == "$size" ]]; then echo "have $out"; exit 0; fi
tmp="$out.part"
: > "$tmp"
for ((start = 0; start < size; start += chunk)); do
    end=$((start + chunk - 1 < size - 1 ? start + chunk - 1 : size - 1))
    for attempt in 1 2 3 4 5; do
        if curl -sfL -r "$start-$end" "$url" -o "$tmp.chunk" && \
           [[ $(stat -c %s "$tmp.chunk") == $((end - start + 1)) ]]; then
            cat "$tmp.chunk" >> "$tmp"; break
        fi
        [[ $attempt == 5 ]] && { echo "Failed range $start-$end of $url" >&2; exit 3; }
        sleep 2
    done
done
rm -f "$tmp.chunk"
mv "$tmp" "$out"
echo "fetched $out ($size bytes)"
