FROM docker.io/nvidia/cuda:13.1.1-runtime-ubuntu24.04@sha256:7ced05425d3bdea47c018551ee001f28081dd409efe1283872cd968ad3c1e957

LABEL org.opencontainers.image.title="AmpWeave"

COPY ampweave /usr/local/bin/ampweave
COPY LICENSE NOTICE THIRD_PARTY.md native-revisions.txt /usr/share/doc/ampweave/
COPY native-notices/ /usr/share/doc/ampweave/native/

ENV HOME=/tmp NVIDIA_VISIBLE_DEVICES=none
WORKDIR /tmp
USER 65534:65534
RUN report=$(/usr/local/bin/ampweave doctor --build-only) \
    && printf '%s\n' "$report" | grep -Eq '"native_build"[[:space:]]*:[[:space:]]*true'

ENTRYPOINT ["/usr/local/bin/ampweave"]
CMD ["--help"]
