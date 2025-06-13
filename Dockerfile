########################  base image  ###########################
FROM python:3.11-slim
LABEL authors="Leon Föckersperger, Armin Stocker"

########################  env / dirs  ###########################
ENV PYTHONUNBUFFERED=1          \
    PYTHONPATH=/app

WORKDIR /app
VOLUME ["/app/data/results"]

########################  deps – keep cache hits  ###############
# 1) requirements first → layer rarely changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

########################  project code & data  ##################
# Copy only what the program really needs
COPY main.py                ./
COPY gurobi.lic             ./
COPY src                    ./src
COPY scenarios              ./scenarios
COPY data/aFRR              ./data/aFRR
COPY data/benchmark_grids   ./data/benchmark_grids

########################  entrypoint  ###########################
ENTRYPOINT ["python", "main.py"]
