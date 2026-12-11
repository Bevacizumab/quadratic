FROM python:3.10-slim-trixie

RUN apt-get update && \
    apt-get install --no-install-recommends -y vim && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /root   

RUN python3 -m venv quadratic && \
    . ~/quadratic/bin/activate && \
    pip install --no-cache-dir openfermion==1.7.1 openfermionpyscf==0.5 numpy scipy matplotlib

WORKDIR /root/src
COPY . .

CMD ["/bin/sh", "-c", "bash"]
