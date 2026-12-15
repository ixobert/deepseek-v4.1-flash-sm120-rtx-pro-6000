FROM ghcr.io/local-inference-lab/vllm:release-10152026

COPY target/release/ds /usr/local/bin/ds
COPY deploy/ds-sm120-entrypoint.sh /usr/local/bin/ds-sm120-entrypoint.sh
RUN chmod +x /usr/local/bin/ds /usr/local/bin/ds-sm120-entrypoint.sh \
    && mkdir -p /opt/ds-sm120/models

WORKDIR /opt/ds-sm120
ENTRYPOINT ["/usr/local/bin/ds-sm120-entrypoint.sh"]
