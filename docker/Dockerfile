# Container with every tool the workflow needs (analysis, callers, Manta, BAMSurgeon).
#   docker build -t origovar -f docker/Dockerfile .
#   docker run --rm -v $PWD:/work -w /work origovar bash run.sh test
# Singularity/Apptainer: apptainer build origovar.sif docker-daemon://origovar:latest
FROM mambaorg/micromamba:1.5.10
USER root
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates procps && rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER
COPY --chown=$MAMBA_USER:$MAMBA_USER envs/ /tmp/envs/
RUN micromamba create -y -n origovar -f /tmp/envs/origovar.yaml && \
    micromamba create -y -n origovar-tools -f /tmp/envs/tools.yaml && \
    micromamba create -y -n origovar-manta -f /tmp/envs/manta.yaml && \
    micromamba create -y -n origovar-bamsurgeon -f /tmp/envs/bamsurgeon.yaml && \
    micromamba clean -a -y
# In config/config.yaml set software.tools_bin, manta_bin and bamsurgeon_bin to
# /opt/conda/envs/origovar-tools/bin, /opt/conda/envs/origovar-manta/bin and /opt/conda/envs/origovar-bamsurgeon/bin.
ENV PATH=/opt/conda/envs/origovar/bin:/opt/conda/envs/origovar-tools/bin:$PATH
COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/origovar
WORKDIR /opt/origovar
CMD ["bash"]
