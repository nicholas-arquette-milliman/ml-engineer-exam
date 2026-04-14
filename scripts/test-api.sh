#!/bin/bash

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Configuration
API_URL=${API_URL:-http://localhost:8000}

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_test() {
    echo -e "${YELLOW}[TEST]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Test sample data
SAMPLE_DATA='{
  "MedInc": 1.6812,
  "HouseAge": 25.0,
  "AveRooms": 4.192200557103064,
  "AveBedrms": 1.0222841225626742,
  "Population": 1392.0,
  "AveOccup": 3.877437325905293,
  "Latitude": 36.06,
  "Longitude": -119.01
}'

BATCH_DATA='{
  "data": [
    {
      "MedInc": 1.6812,
      "HouseAge": 25.0,
      "AveRooms": 4.192200557103064,
      "AveBedrms": 1.0222841225626742,
      "Population": 1392.0,
      "AveOccup": 3.877437325905293,
      "Latitude": 36.06,
      "Longitude": -119.01
    },
    {
      "MedInc": 3.5,
      "HouseAge": 15.0,
      "AveRooms": 5.5,
      "AveBedrms": 1.2,
      "Population": 2000.0,
      "AveOccup": 3.5,
      "Latitude": 37.5,
      "Longitude": -122.0
    }
  ]
}'

test_health() {
    print_test "Testing health endpoint..."
    RESPONSE=$(curl -s -w "\n%{http_code}" ${API_URL}/health)
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)

    if [ "$HTTP_CODE" -eq 200 ]; then
        print_info "✅ Health check passed"
        echo "$BODY" | jq '.'
    else
        print_error "❌ Health check failed (HTTP $HTTP_CODE)"
        exit 1
    fi
}

test_root() {
    print_test "Testing root endpoint..."
    RESPONSE=$(curl -s -w "\n%{http_code}" ${API_URL}/)
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)

    if [ "$HTTP_CODE" -eq 200 ]; then
        print_info "✅ Root endpoint passed"
        echo "$BODY" | jq '.'
    else
        print_error "❌ Root endpoint failed (HTTP $HTTP_CODE)"
        exit 1
    fi
}

test_models() {
    print_test "Testing models endpoint..."
    RESPONSE=$(curl -s -w "\n%{http_code}" ${API_URL}/models)
    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)

    if [ "$HTTP_CODE" -eq 200 ]; then
        print_info "✅ Models endpoint passed"
        echo "$BODY" | jq '.'
    else
        print_error "❌ Models endpoint failed (HTTP $HTTP_CODE)"
        exit 1
    fi
}

test_prediction() {
    MODEL=$1
    print_test "Testing prediction with model: $MODEL..."

    RESPONSE=$(curl -s -w "\n%{http_code}" \
        -X POST "${API_URL}/predict/${MODEL}" \
        -H "Content-Type: application/json" \
        -d "$SAMPLE_DATA")

    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)

    if [ "$HTTP_CODE" -eq 200 ]; then
        print_info "✅ Prediction with $MODEL passed"
        echo "$BODY" | jq '.'
    else
        print_error "❌ Prediction with $MODEL failed (HTTP $HTTP_CODE)"
        echo "$BODY"
        exit 1
    fi
}

test_batch_prediction() {
    MODEL=$1
    print_test "Testing batch prediction with model: $MODEL..."

    RESPONSE=$(curl -s -w "\n%{http_code}" \
        -X POST "${API_URL}/batch-predict/${MODEL}" \
        -H "Content-Type: application/json" \
        -d "$BATCH_DATA")

    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | head -n-1)

    if [ "$HTTP_CODE" -eq 200 ]; then
        print_info "✅ Batch prediction with $MODEL passed"
        echo "$BODY" | jq '.'
    else
        print_error "❌ Batch prediction with $MODEL failed (HTTP $HTTP_CODE)"
        echo "$BODY"
        exit 1
    fi
}

test_invalid_model() {
    print_test "Testing with invalid model..."

    RESPONSE=$(curl -s -w "\n%{http_code}" \
        -X POST "${API_URL}/predict/invalid_model" \
        -H "Content-Type: application/json" \
        -d "$SAMPLE_DATA")

    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)

    if [ "$HTTP_CODE" -eq 404 ]; then
        print_info "✅ Invalid model test passed (correctly returned 404)"
    else
        print_error "❌ Invalid model test failed (expected 404, got $HTTP_CODE)"
        exit 1
    fi
}

# Main test suite
main() {
    print_info "Starting API tests for ${API_URL}"
    print_info "================================================"

    # Check if jq is installed
    if ! command -v jq &> /dev/null; then
        print_error "jq is not installed. Please install it for better output formatting."
        exit 1
    fi

    # Run tests
    test_health
    echo ""

    test_root
    echo ""

    test_models
    echo ""

    test_prediction "linear"
    echo ""

    test_prediction "ridge"
    echo ""

    test_prediction "random_forest"
    echo ""

    test_batch_prediction "linear"
    echo ""

    test_invalid_model
    echo ""

    print_info "================================================"
    print_info "✅ All tests passed!"
}

# Show help
show_help() {
    cat << EOF
Usage: ./scripts/test-api.sh [options]

Options:
    -u, --url URL       API URL (default: http://localhost:8000)
    -h, --help          Show this help message

Environment Variables:
    API_URL             API URL (default: http://localhost:8000)

Examples:
    ./scripts/test-api.sh
    ./scripts/test-api.sh --url http://my-alb-url.com
    API_URL=http://my-alb-url.com ./scripts/test-api.sh
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -u|--url)
            API_URL="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

main
