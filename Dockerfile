# Reproducible container for Five-Layer Physical Truth Auditing & NARGAB Benchmark Suite
# Build: docker build -t gene-ngs:v3.2.4-nargab .
# Smoke test (zero external data):
#   docker run --rm gene-ngs:v3.2.4-nargab python src/nargab_rev2/test_physical_truth_audit_cli.py --unit-only
FROM mambaorg/micromamba:1.5.10

LABEL org.opencontainers.image.title="gene-ngs" \
      org.opencontainers.image.version="v3.2.4-nargab" \
      org.opencontainers.image.description="Five-layer physical truth auditing CLI and GRCh38 targeted somatic cancer sequencing benchmark suite" \
      org.opencontainers.image.source="https://github.com/liyu-1028/gene-ngs" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /opt/gene-ngs

COPY --chown=$MAMBA_USER:$MAMBA_USER environment_nargab.yml /tmp/environment_nargab.yml
RUN micromamba install -y -n base -f /tmp/environment_nargab.yml && \
    micromamba clean --all --yes && \
    rm -f /tmp/environment_nargab.yml

ARG MAMBA_DOCKERFILE_ACTIVATE=1
ENV GENE_NGS_ROOT=/opt/gene-ngs \
    PYTHONUNBUFFERED=1

COPY --chown=$MAMBA_USER:$MAMBA_USER README.md LICENSE CITATION.cff requirements_nargab.txt /opt/gene-ngs/
COPY --chown=$MAMBA_USER:$MAMBA_USER src/ /opt/gene-ngs/src/
COPY --chown=$MAMBA_USER:$MAMBA_USER evaluation/ /opt/gene-ngs/evaluation/

CMD ["python", "src/nargab_rev2/physical_truth_audit_cli.py", "--help"]
