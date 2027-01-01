# A daily pipeline on Azure

Raw files in Blob storage are cleaned, joined and written back as Parquet tables by
`pipeline.py`, on a Ray cluster in Kubernetes (AKS with KubeRay). It is what a real
job looks like, and tests lazy pandas over a real network.

**It ran on Azure at scale 1 on December 31, 2026**, with three E16ads_v6 workers. The
job took 28 s and its totals were those of local runs. The 22 queries gave the engine's
results, in 15.1 s on the cluster, 9.3 s with the engine on one machine, and 7.2 s with
DuckDB there: this data is too small to gain from more machines. `up.sh` took 22
minutes, 12 of them for the image, and a worker was ready in about 100 s. All of it took
42 minutes and about $1.60. Larger data, a machine lost during a job, and the pool
shrinking have not been tried on Azure.

| File | What it does |
|---|---|
| `make_raw.py` | writes the raw files, TPC-H with repeated and incomplete order lines |
| `pipeline.py` | the job: `order_lines`, `daily_revenue`, and checks that fail it |
| `queries.py` | the 22 TPC-H queries, on the cluster, or on one machine with the engine or DuckDB |
| `usage.py` | how busy the machines are in each step and query: CPU, memory, network, disk, task slots |
| `compare.py` | speedup, efficiency and cost of the cluster, from the reports |
| `cluster.bicep` | the cluster, storage, image registry and identity |
| `Dockerfile` | the image, with pandas built from a commit of the fork |
| `job.yaml`, `alone.yaml` | a run on the cluster, and on one machine |
| `up.sh`, `job.sh`, `down.sh` | create everything, run a command, delete everything |

## On this machine

    python make_raw.py --scale 1 --raw /tmp/raw --here
    python pipeline.py --raw /tmp/raw --curated /tmp/curated --local 4

## On Azure

This needs `az` (signed in), `git`, and `kubectl` 1.27 or later. **It costs money from `up.sh`
to `down.sh`**: $3.83 an hour with all three workers (December 2026, West US 3), and
about $0.35 an hour without them. The workers' machines start when a job needs them and
stop about five minutes after it. The rest runs until `down.sh`, which also deletes the
data.

    ./up.sh COMMIT
    ./job.sh raw   'python make_raw.py --scale 100 --raw RAW/tpch-100'
    ./job.sh clean 'python make_raw.py --scale 100 --raw RAW/clean-100 --clean'
    ./job.sh daily 'python pipeline.py --raw RAW/tpch-100 --curated CURATED/tpch-100 --report CURATED/daily.json'
    ./job.sh --alone engine 'python queries.py --on engine --data RAW/clean-100 --out CURATED/queries'
    ./job.sh --alone duckdb 'python queries.py --on duckdb --data RAW/clean-100 --out CURATED/queries'
    ./job.sh queries 'python queries.py --on cluster --data RAW/clean-100 --out CURATED/queries'
    ./down.sh

- Pods reach the storage through a managed identity. There are no keys: the account
  does not accept them.
- Ray itself ended the job once in 16 runs on the local Kubernetes cluster (`task_manager.cc`,
  "Tried to complete task that was not pending"). A job is therefore tried twice.
- A job ends after `MINUTES` (60 by default), and its pods with it.
- To see how a run survives the loss of a machine, delete a worker's pod during it:
  `kubectl delete pod -l ray.io/node-type=worker --field-selector ...`.
- To test the pods on another Kubernetes cluster, `DRY=1 IMAGE=... ACCOUNT=... ./job.sh`
  prints what would be sent.
