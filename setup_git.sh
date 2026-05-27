#!/bin/bash
echo "Setting up git ignore structure..."

# Create necessary directories
mkdir -p data/raw data/processed data/interim
mkdir -p models
mkdir -p logs
mkdir -p reports
mkdir -p notebooks

# Create .gitkeep files
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch data/interim/.gitkeep
touch logs/.gitkeep
touch reports/.gitkeep

# Create models README
cat > models/README.md << 'EOF'
# Trained Models Directory

This directory contains trained model files.
- `fraud_detection_production.pkl` - Production model
- `model_metadata.json` - Model metadata

Models are excluded from git due to size.
EOF

# Initialize git if not already
if [ ! -d .git ]; then
    git init
    echo "Git repository initialized"
fi

# Add .gitignore
echo ".gitignore file is ready"

echo "Setup complete!"