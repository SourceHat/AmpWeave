FROM docker.io/nvidia/cuda:13.1.1-runtime-ubuntu24.04@sha256:7ced05425d3bdea47c018551ee001f28081dd409efe1283872cd968ad3c1e957

LABEL org.opencontainers.image.title="AmpWeave" \
      org.opencontainers.image.source="https://github.com/SourceHat/AmpWeave" \
      org.opencontainers.image.version="0.2.2"

COPY ampweave /usr/local/bin/ampweave
COPY LICENSE NOTICE THIRD_PARTY.md SBOM.spdx.json /usr/share/doc/ampweave/
COPY notices/ /usr/share/doc/ampweave/notices/
COPY third_party/ /usr/share/doc/ampweave/third_party/

ENV HOME=/tmp NVIDIA_VISIBLE_DEVICES=none
WORKDIR /tmp
USER 65534:65534
RUN test "$(/usr/local/bin/ampweave --version)" = "ampweave 0.2.2" \
    && report=$(/usr/local/bin/ampweave doctor --build-only) \
    && printf '%s\n' "$report" | grep -Eq '"native_build"[[:space:]]*:[[:space:]]*true'

ENTRYPOINT ["/usr/local/bin/ampweave"]
CMD ["--help"]
