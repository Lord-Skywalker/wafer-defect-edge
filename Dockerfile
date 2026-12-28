# Stage 1: build native C++17 ONNX Runtime runner on Ubuntu 24.04
FROM ubuntu:24.04 AS builder

ARG ORT_VERSION=1.32.0
ARG ORT_SHA256=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    cmake \
    make \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN ORT_TGZ="onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    && curl -fsSL -o "/tmp/${ORT_TGZ}" \
       "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_TGZ}" \
    && echo "${ORT_SHA256}  /tmp/${ORT_TGZ}" | sha256sum -c - \
    && mkdir -p /opt/ort \
    && tar -xzf "/tmp/${ORT_TGZ}" -C /opt/ort --strip-components=1 \
    && rm -f "/tmp/${ORT_TGZ}"

WORKDIR /src
COPY cpp/ ./cpp/

RUN cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/opt/ort \
    && cmake --build cpp/build --parallel

# Stage 2: minimal offline runtime image (zero compiler, zero Python, zero PyTorch)
FROM ubuntu:24.04 AS runtime

WORKDIR /app

COPY --from=builder /opt/ort/lib/libonnxruntime.so* /opt/ort/lib/
COPY --from=builder /src/cpp/build/wafer_infer /app/wafer_infer
COPY outputs/onnx/wafer_edge_cam.onnx /app/models/wafer_edge_cam.onnx
COPY outputs/onnx/wafer_edge_cam_int8.onnx /app/models/wafer_edge_cam_int8.onnx
COPY cpp/fixtures/test_9wafers.bin /app/fixtures/test_9wafers.bin

ENTRYPOINT ["/app/wafer_infer"]
CMD ["--model", "/app/models/wafer_edge_cam.onnx", "--fixture", "/app/fixtures/test_9wafers.bin", "--quarantine-thresh", "0.75"]
