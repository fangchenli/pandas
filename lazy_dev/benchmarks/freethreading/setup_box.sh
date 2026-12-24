#!/bin/bash
# Fresh Ubuntu box -> both builds of this branch, TPC-H SF-1 and SF-10 data
# in /ft. Builds with GitHub access only for the three meson subprojects.
set -ex
mkdir -p /ft/out && cd /ft
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
command -v g++ && command -v git || (apt-get update && apt-get install -y g++ git)
uv python install 3.14 3.14t
git clone -q --depth 1 -b ${BRANCH:-claude/project-thread-xx7n8m} https://github.com/fangchenli/pandas src
git -C src tag v3.1.0.dev0
COMMON="numpy==2.5.5 pyarrow==27.0.0 python-dateutil Cython==3.3.2 meson-python meson ninja versioneer pip numexpr bottleneck"
for v in 3.14 3.14t; do uv venv -q --python $v v$v; uv pip install -q --only-binary :all: --python v$v/bin/python $COMMON; done
uv pip install -q --python v3.14/bin/python polars duckdb tpchgen-cli
(cd src && meson=/ft/v3.14/bin/meson && $meson subprojects download)
for v in 3.14 3.14t; do
  (source v$v/bin/activate; cd src; pip install . --no-build-isolation --no-deps -Cbuild-dir=/ft/b$v > /ft/build$v.log 2>&1) &
done; wait
for sf in 1 10; do
  v3.14/bin/tpchgen-cli parquet -s $sf --output-dir=/ft/pq$sf
  v3.14/bin/python src/lazy_dev/benchmarks/freethreading/prepare.py /ft/pq$sf /ft/data$sf
done
echo SETUP DONE
