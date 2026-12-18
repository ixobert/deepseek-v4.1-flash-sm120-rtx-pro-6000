FROM nvidia/cuda:13.4.3-runtime-ubuntu24.04

# Standalone Rust + CUDA runtime for ds-sm120 (zero vLLM, zero Python, zero PyTorch).
# Includes only curl + ca-certificates for health/metrics probes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY target/release/ds /usr/local/bin/ds
COPY deploy/ds-sm120-entrypoint.sh /usr/local/bin/ds-sm120-entrypoint.sh
RUN chmod +x /usr/local/bin/ds /usr/local/bin/ds-sm120-entrypoint.sh \
    && mkdir -p /opt/ds-sm120/models

WORKDIR /opt/ds-sm120
ENTRYPOINT ["/usr/local/bin/ds-sm120-entrypoint.sh"]
