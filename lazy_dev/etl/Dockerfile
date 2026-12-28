# The image of the head and the workers: Ray, pandas built at COMMIT, and the pipeline.
#
#     az acr build --registry NAME --image pipeline:COMMIT --build-arg COMMIT=COMMIT .
ARG BASE=python:3.13-slim-bookworm
FROM ${BASE} AS build
ARG COMMIT
ARG REPOSITORY=https://github.com/fangchenli/pandas.git
RUN apt-get update -q && apt-get install -qy --no-install-recommends \
        build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "meson-python>=0.19" "meson>=1.7" ninja "cython>=3.3,<4" \
        versioneer wheel "numpy==2.5.5"
RUN git init -q /src && cd /src && git fetch -q --depth 1 ${REPOSITORY} ${COMMIT} \
    && git checkout -q FETCH_HEAD \
    # pandas takes its version from the tags, and pyarrow does not work with an old one
    && git -c user.name=build -c user.email=build@localhost tag v3.2.0.dev0 \
    && pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .

FROM ${BASE}
# (KubeRay asks a pod with wget whether it is ready)
RUN apt-get update -q && apt-get install -qy --no-install-recommends wget procps \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir "numpy==2.5.5" "pyarrow==27.0.0" "ray[default]==2.61.0" \
        "tpchgen-cli==4.0.0" "duckdb==2.0.0" python-dateutil /wheels/*.whl \
    && rm -r /wheels
COPY --from=build /src/lazy_dev /app/lazy_dev
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 1000 ray && mkdir /spill && chown ray /spill
USER ray
WORKDIR /app/lazy_dev/etl
RUN python -c "import pandas.lazy, pandas, ray; print(pandas.__version__)"
