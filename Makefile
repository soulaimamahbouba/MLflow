# ============================================================
# Makefile — CIFAR-10 MLOps Project
# ============================================================

.PHONY: setup train monitor retrain clean logs dashboard help

# Default target
help:
	@echo "============================================"
	@echo "  CIFAR-10 MLOps — Available Commands"
	@echo "============================================"
	@echo ""
	@echo "  make setup      Start infra + configure services"
	@echo "  make train      Run training pipeline"
	@echo "  make monitor    Run monitoring pipeline"
	@echo "  make retrain    Force retraining"
	@echo "  make clean      Stop all services + remove volumes"
	@echo "  make logs       Show app container logs"
	@echo "  make dashboard  Print dashboard URLs"
	@echo "  make test       Run tests"
	@echo "  make status     Check service health"
	@echo ""

# Start all services and configure infrastructure
setup:
	@echo "🚀 Starting all services..."
	docker compose up -d --build
	@echo ""
	@echo "⏳ Waiting for services to be healthy..."
	@sleep 30
	docker compose exec app bash scripts/setup_infrastructure.sh

# Run training pipeline
train:
	docker compose exec app bash scripts/run_training.sh

# Run monitoring pipeline (drift detection)
monitor:
	docker compose exec app bash scripts/run_monitoring.sh

# Force retraining
retrain:
	docker compose exec -e CNN_EPOCHS=10 app bash scripts/run_training.sh

# Run tests
test:
	docker compose exec app python -m pytest tests/ -v

# Show service status
status:
	@echo "📊 Service Status:"
	@docker compose ps
	@echo ""
	@echo "Health checks:"
	@curl -sf http://localhost:5000/health > /dev/null && echo "  ✅ MLflow (5000)" || echo "  ❌ MLflow (5000)"
	@curl -sf http://localhost:8080/health > /dev/null && echo "  ✅ ZenML  (8080)" || echo "  ❌ ZenML  (8080)"
	@curl -sf http://localhost:9000/minio/health/ready > /dev/null && echo "  ✅ MinIO  (9000)" || echo "  ❌ MinIO  (9000)"

# Print dashboard URLs
dashboard:
	@echo "============================================"
	@echo "  📊 Dashboard URLs"
	@echo "============================================"
	@echo ""
	@echo "  MLflow UI:        http://localhost:5000"
	@echo "  ZenML Dashboard:  http://localhost:8080"
	@echo "  MinIO Console:    http://localhost:9001"
	@echo "    Username: minioadmin"
	@echo "    Password: minioadmin"
	@echo ""

# Show logs
logs:
	docker compose logs -f app

logs-all:
	docker compose logs -f

# Stop everything and remove volumes
clean:
	@echo "🧹 Stopping all services and removing volumes..."
	docker compose down -v --remove-orphans
	@echo "✅ Clean complete."

# Stop services (keep volumes)
stop:
	docker compose down
	@echo "✅ Services stopped (data preserved)."

# Restart all services
restart:
	docker compose restart
	@echo "✅ Services restarted."
