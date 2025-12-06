# Gunicorn WSGI 服务器配置

# 服务器套接字
bind = "127.0.0.1:5000"
backlog = 2048

# 进程命名
proc_name = 'yolov8-ecommerce-inventory'

# 工作进程
workers = 4
worker_class = "sync"
worker_connections = 1000
timeout = 30
keepalive = 2

# 日志
accesslog = "logs/access.log"
errorlog = "logs/error.log"
loglevel = "info"
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s "%(f)s" "%(a)s"'

# 服务器机制
daemon = False
pidfile = None
umask = 0
user = None
group = None
tmp_upload_dir = None

# SSL
keyfile = None
certfile = None
ca_certs = None
ssl_version = None
ciphers = None

# 安全
limit_request_line = 4094
limit_request_fields = 100
limit_request_field_size = 8190

# 应用
raw_env = []
