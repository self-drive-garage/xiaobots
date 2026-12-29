FROM vllm/vllm-openai@sha256:c2e25b009b8319d13555ef770547208444d6d5d8ab6eed6ef407871863a32ec1

# Only the linker may search the toolkit's stub directory. Execution uses the host driver.
ENV PYTHONPATH=/opt/hyperflare:/opt/hyperflare/vendor \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    PYTHONDONTWRITEBYTECODE=1
COPY install.py /opt/hyperflare/
RUN python3 /opt/hyperflare/install.py install

COPY . /opt/hyperflare/
RUN python3 /opt/hyperflare/patch.py "$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent)')"
