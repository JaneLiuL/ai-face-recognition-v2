# 使用Ubuntu 22.04作为基础镜像，然后手动安装CUDA
FROM ubuntu:22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgcc-s1 \
    libstdc++6 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 创建Python软链接
RUN ln -s /usr/bin/python3 /usr/bin/python

# 升级pip
RUN python -m pip install --upgrade pip

# 复制requirements.txt
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 创建insightface模型目录
RUN mkdir -p /root/.insightface/models

# 复制本地的insightface模型文件
COPY insightface/models/buffalo_l /root/.insightface/models/buffalo_l

# 复制应用代码
COPY . .

# 创建known_faces目录（如果不存在）
RUN mkdir -p known_faces

# 暴露端口
EXPOSE 5000

# 设置健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# 启动命令
CMD ["python", "face_server3.py"]
