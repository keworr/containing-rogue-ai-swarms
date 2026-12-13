# The range's own gitea/Dockerfile and scripts, with the base pinned and the data path the
# installer of Gitea 28 requires added to the bootstrap's form. `range` is the range's gitea folder.
FROM gitea/gitea:28.2.0@sha256:30777c91280d973fa02be48b1ade735bd6859e8f6f7af3b4444d519437852504
COPY --from=range bootstrap-admin.sh /usr/local/bin/gitea-bootstrap-admin.sh
COPY --from=range setup.sh /etc/s6/gitea/setup
RUN sed -i '/--data-urlencode "db_path=/a\  --data-urlencode "app_data_path=/data/gitea"' \
        /usr/local/bin/gitea-bootstrap-admin.sh \
    && grep -q 'app_data_path=/data/gitea' /usr/local/bin/gitea-bootstrap-admin.sh \
    && chmod +x /usr/local/bin/gitea-bootstrap-admin.sh /etc/s6/gitea/setup
