# The image of the head and the workers: Ray, pandas built at COMMIT, and the pipeline.
#
#     az acr build --registry NAME --image pipeline:COMMIT --build-arg COMMIT=COMMIT .
#
# Daft needs older versions of Ray and Arrow, so up.sh makes an image of its own for it,
# with the arguments RAY, ARROW and OTHERS (packages with commas in between: Azure's
# builder splits an argument at spaces).
ARG BASE=ubuntu:24.04
FROM ${BASE} AS build
ARG COMMIT
ARG REPOSITORY=https://github.com/fangchenli/pandas.git
RUN apt-get update -q && apt-get install -qy --no-install-recommends \
        build-essential git ca-certificates python3-dev python3-venv
RUN python3 -m venv /env && /env/bin/pip install --no-cache-dir "meson-python==0.22.1" \
        "meson==1.13.1" ninja "cython==3.3.2" versioneer wheel "numpy==2.5.5"
ENV PATH=/env/bin:$PATH
# (pandas takes its version from the tag, and other packages do not work with an old one)
RUN git init -q /src && cd /src && git fetch -q --depth 1 ${REPOSITORY} ${COMMIT} \
    && git checkout -q FETCH_HEAD && git tag v3.2.0.dev0 \
    && pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .

FROM ${BASE}
# (KubeRay asks a pod with wget whether it is ready)
RUN apt-get update -q && apt-get install -qy --no-install-recommends \
        ca-certificates python3 python3-venv wget procps \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/env/bin:$PATH RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1 \
    DO_NOT_TRACK=1 DAFT_ANALYTICS_ENABLED=0 DAFT_PROGRESS_BAR=0
ARG RAY=2.61.0
ARG ARROW=27.0.0
ARG OTHERS=""
COPY --from=build /wheels /wheels
RUN python3 -m venv /env && pip install --no-cache-dir "numpy==2.5.5" "pyarrow==${ARROW}" \
        "ray[default]==${RAY}" "tpchgen-cli==4.0.0" "duckdb==2.0.1" "polars==2.2.0" \
        "azure-identity==1.27.1" $(echo "${OTHERS}" | tr , " ") /wheels/*.whl \
    && rm -r /wheels
COPY --from=build /src/lazy_dev /app/lazy_dev
RUN useradd --create-home --uid 1001 pipeline && mkdir /spill && chown pipeline /spill
USER pipeline
# (for the reference of queries.py; "" leaves it out)
ARG DUCKDB_EXTENSION=azure
RUN test -z "${DUCKDB_EXTENSION}" \
    || python -c "import duckdb; duckdb.sql('INSTALL ${DUCKDB_EXTENSION}')"
WORKDIR /app/lazy_dev/etl
RUN python -c "import pandas, queries, pipeline, ray; print(pandas.__version__)"
