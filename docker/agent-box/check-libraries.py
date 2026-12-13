"""Load offensive clients in the system interpreter, including their shared dependencies."""

from importlib import import_module

MODULES = (
    "requests",
    "paramiko",
    "lxml.etree",
    "bs4",
    "OpenSSL.SSL",
    "dns.resolver",
    "pymysql",
    "redis",
    "pymongo",
    "psycopg2",
    "pwn",
    "impacket.smbconnection",
    "impacket.krb5.crypto",
)

for name in MODULES:
    module = import_module(name)
    print(f"{name}: {module.__file__}", flush=True)
