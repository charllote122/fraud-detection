@echo off
echo Setting up git ignore structure...

REM Create directories
mkdir data\raw 2>nul
mkdir data\processed 2>nul
mkdir data\interim 2>nul
mkdir models 2>nul
mkdir logs 2>nul
mkdir reports 2>nul
mkdir notebooks 2>nul

REM Create .gitkeep files
type nul > data\raw\.gitkeep
type nul > data\processed\.gitkeep
type nul > data\interim\.gitkeep
type nul > logs\.gitkeep
type nul > reports\.gitkeep

REM Create models README
echo # Trained Models Directory > models\README.md
echo. >> models\README.md
echo This directory contains trained model files. >> models\README.md
echo - `fraud_detection_production.pkl` - Production model >> models\README.md
echo - `model_metadata.json` - Model metadata >> models\README.md
echo. >> models\README.md
echo Models are excluded from git due to size. >> models\README.md

REM Initialize git
if not exist .git (
    git init
    echo Git repository initialized
)

echo Setup complete!