# put.sh DIR REF KERNELS: a copy of the package at REF for PD=DIR, kernels of the build but those in wip_tools/KERNELS
cd /w/pandas; D=/tmp/pq/${1:?}; rm -rf "$D"; mkdir -p $D; git archive $2 pandas | tar x -C $D; rm -rf $D/pandas/tests
(cd build/cp313; find pandas -name '*.so' | while read f; do cp $f $D/$f; done); [ -n "$3" ] && cp lazy_dev/wip_tools/$3/*.so $D/pandas/_libs/
cp $(find build/cp313 -name _version_meson.py | head -1) $D/pandas/; cp $(find build/cp313 -name '_cyutility*.so' | head -1) $D/pandas/_libs/; cd /tmp; PD=$1 /w/v/bin/python -c "import sys; sys.path.insert(0,'/tmp/pq'); import which,pandas,pandas.lazy; print(pandas.__file__)"
