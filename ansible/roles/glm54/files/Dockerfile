ARG BASE
FROM ${BASE}
WORKDIR /sgl-workspace/sglang
# Adapted from gluttony-10/sglang, Apache-2.0, c176bcd6, without the EAGLE tweak.
# https://github.com/JustinTong0323/sglang/pull/52
# Use single-stream indexing per issuecomment-8209099869 and unfused PyTorch top-k.
COPY sm120.patch /tmp/glm54-sm120.patch
RUN patch -p1 --fuzz=0 --batch < /tmp/glm54-sm120.patch
# Upstream ships root-only Python sources. The server runs as the GLM uid.
RUN chmod -R a+rX python/sglang
