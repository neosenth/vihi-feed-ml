# Build stage
FROM cr.xsenth.com/library/python:3.12-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install poetry
RUN pip install poetry==2.3.1

# Set working directory
WORKDIR /app

# Copy .netrc for private repository access
COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

# Copy dependency files
COPY pyproject.toml poetry.lock ./

# Configure poetry to not create a virtualenv in the container
RUN poetry config virtualenvs.create false

# Install dependencies (ignoring dev dependencies)
RUN poetry install --no-root --only main

# Final stage
FROM cr.xsenth.com/library/python:3.12-slim

# Install runtime dependencies (like libpq for psycopg2)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -g 1001 vihi && \
    useradd -u 1001 -g vihi -s /bin/sh -m vihi

# Set working directory
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy source code
COPY . .

# Change ownership to non-root user
RUN chown -R vihi:vihi /app

# Switch to non-root user
USER vihi

# Expose port
EXPOSE 50051

# Health check (using a simple python health script or curl to the service port if it was HTTP)
# For gRPC, we can use grpc_health_probe if available, or just check the port
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:50051 || exit 1

# Run the application
ENTRYPOINT ["python", "-m", "app.main"]
