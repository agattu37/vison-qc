# VisionQC - Automated Visual Quality Inspection Pipeline

# Default configuration
CONFIG ?= configs/synthetic.yaml
PYTHON ?= python3
PY = PYTHONPATH=src $(PYTHON)

# Read dataset and output paths from the selected configuration
DATA_ROOT = $(shell $(PY) -c "from visionqc.config import Config; print(Config.from_yaml('$(CONFIG)').data.root)")
RUN_DIR = $(shell $(PY) -c "from visionqc.config import Config; print(Config.from_yaml('$(CONFIG)').run_dir)")

# Docker image configuration
IMAGE_NAME ?= visionqc:latest

# Available pipeline commands
.PHONY: help setup data check-data splits padim autoencoder classifier evaluate all serve test test-fast docker docker-run clean

# Display available commands
help:
	@echo "VisionQC - Available Commands"
	@echo "-----------------------------"
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-16s %s\n", $$1, $$2}'

# Install project dependencies
setup: ## Install required Python packages
	$(PYTHON) -m pip install -r requirements.txt

# Generate synthetic data only when using the synthetic configuration
data: ## Prepare the selected dataset
ifeq ($(CONFIG),configs/synthetic.yaml)
	$(PY) -m visionqc.data.synthetic --root data/synthetic
else
	@echo "Using existing dataset: $(DATA_ROOT)"
	@$(MAKE) check-data
endif

# Verify the dataset directory structure
check-data: ## Validate dataset paths
	@test -n "$(DATA_ROOT)" || (echo "Invalid dataset configuration"; exit 1)
	@test -d "$(DATA_ROOT)/train/good" || (echo "Missing training images"; exit 1)
	@test -d "$(DATA_ROOT)/test" || (echo "Missing test images"; exit 1)
	@echo "Dataset validation completed."

# Build training, validation and test splits
splits: check-data ## Create the dataset split manifest
	@test -n "$(RUN_DIR)" || (echo "Invalid output directory"; exit 1)
	mkdir -p "$(RUN_DIR)"
	$(PY) -m visionqc.data.splits \
		--root "$(DATA_ROOT)" \
		--out "$(RUN_DIR)/splits.json" \
		--holdout-frac $(shell $(PY) -c "from visionqc.config import Config; print(Config.from_yaml('$(CONFIG)').data.holdout_frac)") \
		--val-frac $(shell $(PY) -c "from visionqc.config import Config; print(Config.from_yaml('$(CONFIG)').data.val_frac)") \
		--seed $(shell $(PY) -c "from visionqc.config import Config; print(Config.from_yaml('$(CONFIG)').seed)")

# Fit the PaDiM anomaly detector
padim: ## Fit PaDiM using normal training images
	$(PY) -m visionqc.fit_padim --config "$(CONFIG)"

# Train the autoencoder baseline
autoencoder: ## Train the autoencoder model
	$(PY) -m visionqc.train_autoencoder --config "$(CONFIG)"

# Train the supervised defect classifier
classifier: ## Train the ResNet classifier
	$(PY) -m visionqc.train_classifier --config "$(CONFIG)"

# Evaluate trained models and generate performance reports
evaluate: ## Calibrate thresholds and evaluate model performance
	$(PY) -m visionqc.evaluate --config "$(CONFIG)"

# Run each pipeline stage in the correct order
all: ## Execute the complete inspection pipeline
	$(MAKE) data
	$(MAKE) splits
	$(MAKE) padim
	$(MAKE) autoencoder
	$(MAKE) classifier
	$(MAKE) evaluate
	@echo "Pipeline completed successfully."
	@echo "Evaluation report: $(RUN_DIR)/results.md"

# Start the FastAPI inspection service
serve: ## Start the local API server
	@test -n "$(RUN_DIR)" || (echo "Invalid output directory"; exit 1)
	VISIONQC_RUN_DIR="$(RUN_DIR)" $(PY) -m uvicorn \
		visionqc.api.main:app --reload --port 8000

# Execute all automated tests
test: ## Run the complete test suite
	$(PY) -m pytest -v

# Execute automated tests excluding slow tests
test-fast: ## Run fast tests
	$(PY) -m pytest -q -m "not slow"

# Build the Docker image
docker: ## Build the Docker container image
	docker build -t "$(IMAGE_NAME)" .

# Run the containerized inspection service
docker-run: ## Start the Docker container
	@test -n "$(RUN_DIR)" || (echo "Invalid output directory"; exit 1)
	docker run --rm -p 8000:8000 \
		-e VISIONQC_RUN_DIR="/app/$(RUN_DIR)" \
		"$(IMAGE_NAME)"

# Remove temporary files while preserving trained models
clean: ## Remove Python and pytest cache files
	rm -rf .pytest_cache/
	find src tests -type d -name '__pycache__' -exec rm -rf {} +
	@echo "Cache files removed."
