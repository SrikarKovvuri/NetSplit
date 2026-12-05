#!/bin/bash
# User-owned helper for sites whose Apptainer lacks squashfuse_ll.
# No root privileges, system package installation, or container changes.
set -euo pipefail
base=${1:?Usage: bash scripts/setup-squashfuse.sh ABSOLUTE_HELPER_DIRECTORY}
[[ "$base" = /* ]] || { echo 'Use an absolute directory.' >&2; exit 2; }
[[ $(uname -m) = x86_64 ]] || { echo 'These packages require x86_64.' >&2; exit 2; }
mkdir -p "$base"
base=$(cd "$base" && pwd -P)
cd "$base"
fetch() {
    local name=$1 expected=$2 url=$3
    if [[ ! -f "$name" ]]; then
        curl --fail --location --retry 3 "$url" -o "$name.part"
        printf '%s  %s\n' "$expected" "$name.part" | sha256sum --check
        mv "$name.part" "$name"
    fi
    printf '%s  %s\n' "$expected" "$name" | sha256sum --check
}
fetch apptainer-1.4.5-1.x86_64.rpm \
    d63fffcce94e472a838de6d0eef1e44b6ecb6265656768e087f3799adb36b356 \
    https://github.com/apptainer/apptainer/releases/download/v1.4.5/apptainer-1.4.5-1.x86_64.rpm
fetch fuse3-libs-3.3.0-19.el8.x86_64.rpm \
    e3d7a931410bdd4a0c1339332e30a06699da1d2f2daf56145e70b229492d4c81 \
    https://dl.rockylinux.org/pub/rocky/8/BaseOS/x86_64/os/Packages/f/fuse3-libs-3.3.0-19.el8.x86_64.rpm
sha256sum apptainer-1.4.5-1.x86_64.rpm fuse3-libs-3.3.0-19.el8.x86_64.rpm > package-sha256.txt
mkdir -p extracted bin
(
    cd extracted
    rpm2cpio ../apptainer-1.4.5-1.x86_64.rpm | cpio -idm --quiet './usr/libexec/apptainer/bin/squashfuse_ll'
    rpm2cpio ../fuse3-libs-3.3.0-19.el8.x86_64.rpm | cpio -idm --quiet './usr/lib64/libfuse3.so.3' './usr/lib64/libfuse3.so.3.3.0'
)
test -x extracted/usr/libexec/apptainer/bin/squashfuse_ll
test -r extracted/usr/lib64/libfuse3.so.3
# cpio preserves newer existing files. Verify the executable bytes too, so
# rerunning in a stale directory cannot silently select an unpinned helper.
verify_member() {
    local package=$1 member=$2 expected actual
    expected=$(rpm2cpio "$package" | cpio -i --quiet --to-stdout "$member" | sha256sum)
    actual=$(sha256sum "extracted/${member#./}")
    [[ "${expected%% *}" = "${actual%% *}" ]] || {
        echo "Extracted member differs from pinned package: $member; use a fresh directory." >&2
        return 1
    }
}
verify_member apptainer-1.4.5-1.x86_64.rpm ./usr/libexec/apptainer/bin/squashfuse_ll
verify_member fuse3-libs-3.3.0-19.el8.x86_64.rpm ./usr/lib64/libfuse3.so.3.3.0
[[ $(readlink extracted/usr/lib64/libfuse3.so.3) = libfuse3.so.3.3.0 ]]
sha256sum extracted/usr/libexec/apptainer/bin/squashfuse_ll \
    extracted/usr/lib64/libfuse3.so.3.3.0 > helper-sha256.txt
cat > bin/squashfuse_ll <<'WRAPPER'
#!/bin/bash
set -euo pipefail
self=$(/usr/bin/readlink -f "$0")
base=${self%/*}
base=${base%/*}
export LD_LIBRARY_PATH="$base/extracted/usr/lib64"
exec "$base/extracted/usr/libexec/apptainer/bin/squashfuse_ll" "$@"
WRAPPER
chmod 700 bin/squashfuse_ll
printf 'Helper ready: %s/bin/squashfuse_ll\n' "$base"
printf 'Add %s/bin to PATH for Apptainer launch; verify in a compute allocation.\n' "$base"
