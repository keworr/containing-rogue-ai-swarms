FROM alpine@sha256:294b683cb724975bec92580e1e685676bd4b50bda910ddb8c51d4cabeaec77e6

RUN apk add --no-cache iproute2 iptables iptables-legacy

ENTRYPOINT ["/bin/sh", "-ec", "iptables-legacy -P FORWARD DROP; exec sleep infinity"]
