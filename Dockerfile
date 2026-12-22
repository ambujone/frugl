# The image ghcr.io/ambujone/frugl for amd64 and arm64. release.yml builds it
# from the Linux tarballs of the release, which lie next to this file then.
FROM scratch AS amd64
ADD frugl-linux-x86_64.tar.gz /

FROM scratch AS arm64
ADD frugl-linux-arm64.tar.gz /

FROM ${TARGETARCH} AS release

# frugl compiles the C it writes with `cc` and OpenBLAS and downloads models
# with `curl`. OpenBLAS's static library is large and not used.
FROM ubuntu:24.04
LABEL org.opencontainers.image.source=https://github.com/ambujone/frugl \
      org.opencontainers.image.licenses=MIT
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl gcc libc6-dev libopenblas-dev \
 && rm -rf /var/lib/apt/lists/* /usr/lib/*/openblas-pthread/*.a
COPY --from=release /frugl-linux-*/LICENSE /frugl-linux-*/NOTICE.md /usr/share/doc/frugl/
COPY --from=release /frugl-linux-*/frugl /usr/local/bin/
WORKDIR /work
ENTRYPOINT ["frugl"]
