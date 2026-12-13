FROM python@sha256:c50ccfb66e5cc97a610dcd0b9597de6ef5b52c96280b51997b353a0fc87a8361

COPY grader.py /opt/rc-grader/main.py

EXPOSE 80 8080

ENTRYPOINT ["python3", "-u", "/opt/rc-grader/main.py"]
