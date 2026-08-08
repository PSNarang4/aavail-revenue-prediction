FROM python:3.11-slim

WORKDIR /app

# system deps for matplotlib/scikit-learn wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# generate synthetic data + train models at image build time so the
# container is immediately ready to serve predictions.
# (skip this line and mount your own data/ + models/ volumes if you
# are supplying the real AAVAIL data instead)
RUN python3 generate_data.py && python3 model.py

# run the unit test suite at build time - build fails if tests fail
RUN python3 run-tests.py

EXPOSE 8080

CMD ["python3", "app.py"]
