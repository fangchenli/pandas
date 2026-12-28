set -x; mkdir -p /w /d /tmp/pq /tmp/tpcds/sf1; cd /w
which git gcc curl || { apt-get update -qq; apt-get install -y -qq build-essential git curl pkg-config >/dev/null; }
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
( uv venv --python 3.13 /w/vd; VIRTUAL_ENV=/w/vd uv pip install duckdb==2.0.0 duckdb-extension-tpcds pyarrow; /w/vd/bin/python - <<'P'
import duckdb,json,os,glob
os.makedirs("/d/sf10",exist_ok=True)
c=duckdb.connect("/d/x.db",config={"allow_unsigned_extensions":"true"})
x=glob.glob("/w/vd/lib/python3*/site-packages/**/tpcds.duckdb_extension*",recursive=True); c.execute(f"load '{x[0]}'")
c.execute("call dsdgen(sf=10)")
for (t,) in c.execute("select table_name from information_schema.tables").fetchall():
    cols=",".join(f'"{n}"::double "{n}"' if "DECIMAL" in y else f'"{n}"' for n,y,*_ in c.execute(f"describe {t}").fetchall()); c.execute(f"copy (select {cols} from {t}) to '/d/sf10/{t}.parquet' (format parquet)")
json.dump({str(a):b for a,b in c.execute("select query_nr,query from tpcds_queries()").fetchall()},open("/d/queries.json","w"))
c.close(); os.remove("/d/x.db"); print("DATA DONE")
P
) > /w/data.log 2>&1 &
ln -sfn /d/sf10 /tmp/tpcds/sf10; ln -sf /d/queries.json /tmp/tpcds/sf1/queries.json
git clone -q --depth 60 --single-branch -b claude/project-thread-f6jppp https://github.com/fangchenli/pandas.git pandas
cd pandas; git tag v3.2.0.dev0
uv venv --python 3.13 /w/v; export VIRTUAL_ENV=/w/v
uv pip install pip meson-python==0.22.1 meson==1.12.1 ninja Cython==3.3.2 versioneer==0.30 numpy==2.5.3 pyarrow==26.0.1 duckdb==2.0.1 sqlglot==30.41.0 numexpr==2.14.2 Bottleneck==1.6.1 chronon-profiler==0.17.1 python-dateutil tzdata pytest pytest-xdist hypothesis
export PATH=/w/v/bin:$PATH; cp lazy_dev/wip_tools/*.* /tmp/pq/
pip install -e . --no-build-isolation -v > /w/build.log 2>&1; tail -2 /w/build.log | cut -c1-200; python -c "import pandas,pandas.lazy;print(pandas.__version__)"
bash /tmp/pq/put.sh v33 6a19f6dcd1 old; bash /tmp/pq/put.sh new HEAD new; wait; echo SETUP DONE
