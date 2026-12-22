#!/usr/bin/env bash
# Prepares one machine: the local disk as /data, and pandas built at COMMIT.
#
#     setup.sh COMMIT HOURS
#
# Can run again: it does what is still missing.
set -euo pipefail

commit=$1
hours=$2
export DEBIAN_FRONTEND=noninteractive

sudo shutdown -P "+$((hours * 60))"

if ! mountpoint -q /data; then
    disk=$(lsblk -dnpo NAME,MODEL | awk '/Amazon EC2 NVMe Instance Storage/ {print $1; exit}')
    if [ -z "$disk" ]; then
        echo "no local NVMe disk" >&2
        exit 1
    fi
    # only a disk that has nothing on it
    sudo blkid "$disk" > /dev/null || sudo mkfs.ext4 -q -E nodiscard "$disk"
    sudo mkdir -p /data
    sudo mount -o noatime "$disk" /data
fi
sudo chown "$USER" /data
mkdir -p /data/spill

if [ "$(cat ~/built 2> /dev/null)" = "$commit" ]; then
    exit 0
fi
cloud-init status --wait > /dev/null || true
sudo apt-get update -q
sudo apt-get install -qy build-essential git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --clear --python 3.13 ~/env
~/.local/bin/uv pip install --python ~/env/bin/python \
    "meson-python>=0.19" "meson>=1.7" ninja "cython>=3.3,<4" versioneer wheel \
    "numpy==2.5.5" "pyarrow==27.0.0" "ray[default]==2.61.0" "tpchgen-cli==4.0.0" \
    boto3 bottleneck numexpr python-dateutil duckdb

if [ ! -d ~/pandas ]; then
    git clone -q --filter=blob:none https://github.com/fangchenli/pandas.git ~/pandas
fi
cd ~/pandas
git fetch -q origin
git checkout -q "$commit"
# pandas takes its version from the tags, and the fork does not have the newest.
# With an old version, pyarrow would not work with it.
git tag -f v3.2.0.dev0 "$commit"
PATH=~/env/bin:$PATH ~/.local/bin/uv pip install --python ~/env/bin/python \
    --no-build-isolation --no-deps .
cd ~
~/env/bin/python -c "import pandas.lazy, pandas; print('pandas', pandas.__version__)"
echo "$commit" > ~/built
