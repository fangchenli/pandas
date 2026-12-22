# TPC-H on a real cluster

Four r6id.4xlarge on AWS (16 vCPU, 128 GB, local NVMe each), started by Ray's
cluster launcher. The question it answers: how much faster are four machines
than the engine on one of them, and how much of the time is the network.

## Before

- On a laptop: `pip install "ray[default]==2.61.0" boto3`, the AWS CLI signed
  in, and a clone of this branch. The commit has to be pushed, because the
  machines build it.
- The EC2 quota "Running On-Demand Standard instances" (L-1216C47A) at 64
  vCPUs or more in the region. New accounts have 5.
- The AWS user may create EC2 instances, key pairs, security groups and
  placement groups, and an IAM role for the head node.

## Run

```bash
cd lazy_dev/cluster
./up.sh us-east-1 us-east-1a 6         # region, zone, hours until they end
ray exec aws.filled.yaml "~/env/bin/python ~/pandas/lazy_dev/cluster/make_data.py --scale 100"
ray exec aws.filled.yaml "~/env/bin/python ~/pandas/lazy_dev/cluster/bench.py --data /data/tpch-100"
ray rsync-down aws.filled.yaml /home/ubuntu/results/ results/
ray down -y aws.filled.yaml
```

`ray up` returns when the head node is ready. The three others follow, and both
scripts wait for them. If the zone has no r6id.4xlarge, name another one.

Try `--scale 1` and `--data /data/tpch-1` first: it finds a broken setup in a
minute.

## Cost

About $4.84 an hour for the four in us-east-1 (December 2026), plus their small
EBS disks. Each machine shuts down and is terminated after the hours given to
`up.sh`, also when nobody runs `ray down`. Look at the EC2 console afterwards
all the same: the timer is set by `setup.sh`, so a machine that fails before
that has none.

## What it measures

`bench.py` runs each query with the engine on the head node, then on the
cluster, three times each, and compares the results. Files are in the page cache
after the first run. `results/*.json` has the seconds of every run, the GB sent
over the network, the tasks and longest task of every stage, and any fallback.
`--threads` sets the threads of each task (4: four tasks on a machine),
`--partitions` the parts of a query, for less memory at a time.
