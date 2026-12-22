#!/bin/bash
# Test script for causers package

set -e

echo "Running tests for causers package..."

# Run Rust tests
echo "Running Rust tests..."
cargo test

# Build optimized editable extension
echo "Building optimized editable extension..."
maturin develop --release

# Run Python tests
echo "Running Python tests..."
python -m pytest tests/ -v

echo "All tests passed!"