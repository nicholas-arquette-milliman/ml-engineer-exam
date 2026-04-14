#!/bin/bash

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
AWS_REGION=${AWS_REGION:-us-east-1}
ENVIRONMENT=${ENVIRONMENT:-ml-inference}
ECR_REPOSITORY=${ECR_REPOSITORY:-ml-inference-api}

# Functions
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    print_info "Checking prerequisites..."

    if ! command -v aws &> /dev/null; then
        print_error "AWS CLI not found. Please install it first."
        exit 1
    fi

    if ! command -v docker &> /dev/null; then
        print_error "Docker not found. Please install it first."
        exit 1
    fi

    print_info "Prerequisites check passed!"
}

# Setup ECR repository
setup_ecr() {
    print_info "Setting up ECR repository..."

    aws cloudformation deploy \
        --stack-name "${ENVIRONMENT}-ecr" \
        --template-file infrastructure/cloudformation-ecr.yml \
        --parameter-overrides RepositoryName=${ECR_REPOSITORY} \
        --region ${AWS_REGION} \
        --capabilities CAPABILITY_NAMED_IAM

    REPO_URI=$(aws cloudformation describe-stacks \
        --stack-name "${ENVIRONMENT}-ecr" \
        --query 'Stacks[0].Outputs[?OutputKey==`RepositoryUri`].OutputValue' \
        --output text \
        --region ${AWS_REGION})

    print_info "ECR Repository URI: ${REPO_URI}"
    echo ${REPO_URI}
}

# Build and push Docker image
build_and_push() {
    print_info "Building and pushing Docker image..."

    # Get ECR repository URI
    REPO_URI=$(aws cloudformation describe-stacks \
        --stack-name "${ENVIRONMENT}-ecr" \
        --query 'Stacks[0].Outputs[?OutputKey==`RepositoryUri`].OutputValue' \
        --output text \
        --region ${AWS_REGION})

    if [ -z "${REPO_URI}" ]; then
        print_error "ECR repository not found. Please run setup-ecr first."
        exit 1
    fi

    # Login to ECR
    print_info "Logging in to ECR..."
    aws ecr get-login-password --region ${AWS_REGION} | \
        docker login --username AWS --password-stdin ${REPO_URI}

    # Build image
    print_info "Building Docker image..."
    docker build -t ${ECR_REPOSITORY}:latest .

    # Tag image
    docker tag ${ECR_REPOSITORY}:latest ${REPO_URI}:latest
    IMAGE_TAG=$(git rev-parse --short HEAD)
    docker tag ${ECR_REPOSITORY}:latest ${REPO_URI}:${IMAGE_TAG}

    # Push image
    print_info "Pushing image to ECR..."
    docker push ${REPO_URI}:latest
    docker push ${REPO_URI}:${IMAGE_TAG}

    print_info "Image pushed successfully!"
    print_info "  - ${REPO_URI}:latest"
    print_info "  - ${REPO_URI}:${IMAGE_TAG}"
}

# Deploy ECS infrastructure
deploy_ecs() {
    print_info "Deploying ECS infrastructure..."

    # Get ECR repository URI
    REPO_URI=$(aws cloudformation describe-stacks \
        --stack-name "${ENVIRONMENT}-ecr" \
        --query 'Stacks[0].Outputs[?OutputKey==`RepositoryUri`].OutputValue' \
        --output text \
        --region ${AWS_REGION})

    if [ -z "${REPO_URI}" ]; then
        print_error "ECR repository not found. Please run setup-ecr first."
        exit 1
    fi

    aws cloudformation deploy \
        --stack-name "${ENVIRONMENT}-ecs" \
        --template-file infrastructure/cloudformation-ecs.yml \
        --parameter-overrides \
            EnvironmentName=${ENVIRONMENT} \
            ImageUri=${REPO_URI}:latest \
            DesiredCount=2 \
            ContainerCpu=512 \
            ContainerMemory=1024 \
        --region ${AWS_REGION} \
        --capabilities CAPABILITY_NAMED_IAM

    print_info "ECS infrastructure deployed successfully!"

    # Get outputs
    ALB_URL=$(aws cloudformation describe-stacks \
        --stack-name "${ENVIRONMENT}-ecs" \
        --query 'Stacks[0].Outputs[?OutputKey==`LoadBalancerURL`].OutputValue' \
        --output text \
        --region ${AWS_REGION})

    print_info "Application URL: ${ALB_URL}"
    print_info "Health Check: ${ALB_URL}/health"
    print_info "API Docs: ${ALB_URL}/docs"
}

# Cleanup infrastructure
cleanup() {
    print_warn "Cleaning up infrastructure..."

    # Delete ECS stack
    print_info "Deleting ECS stack..."
    aws cloudformation delete-stack \
        --stack-name "${ENVIRONMENT}-ecs" \
        --region ${AWS_REGION} || true

    aws cloudformation wait stack-delete-complete \
        --stack-name "${ENVIRONMENT}-ecs" \
        --region ${AWS_REGION} || true

    # Empty ECR repository
    print_info "Emptying ECR repository..."
    aws ecr batch-delete-image \
        --repository-name ${ECR_REPOSITORY} \
        --region ${AWS_REGION} \
        --image-ids "$(aws ecr list-images --repository-name ${ECR_REPOSITORY} --region ${AWS_REGION} --query 'imageIds[*]' --output json)" \
        || echo "No images to delete"

    # Delete ECR stack
    print_info "Deleting ECR stack..."
    aws cloudformation delete-stack \
        --stack-name "${ENVIRONMENT}-ecr" \
        --region ${AWS_REGION} || true

    aws cloudformation wait stack-delete-complete \
        --stack-name "${ENVIRONMENT}-ecr" \
        --region ${AWS_REGION} || true

    print_info "Cleanup complete!"
}

# Show help
show_help() {
    cat << EOF
Usage: ./scripts/deploy.sh [command]

Commands:
    check           Check prerequisites
    setup-ecr       Setup ECR repository
    build-push      Build and push Docker image
    deploy-ecs      Deploy ECS infrastructure
    deploy-all      Run full deployment (setup-ecr + build-push + deploy-ecs)
    cleanup         Cleanup all AWS resources

Environment Variables:
    AWS_REGION          AWS region (default: us-east-1)
    ENVIRONMENT         Environment name (default: ml-inference)
    ECR_REPOSITORY      ECR repository name (default: ml-inference-api)

Examples:
    ./scripts/deploy.sh check
    ./scripts/deploy.sh deploy-all
    ./scripts/deploy.sh cleanup
EOF
}

# Main
main() {
    case "${1:-help}" in
        check)
            check_prerequisites
            ;;
        setup-ecr)
            check_prerequisites
            setup_ecr
            ;;
        build-push)
            check_prerequisites
            build_and_push
            ;;
        deploy-ecs)
            check_prerequisites
            deploy_ecs
            ;;
        deploy-all)
            check_prerequisites
            setup_ecr
            build_and_push
            deploy_ecs
            ;;
        cleanup)
            cleanup
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            print_error "Unknown command: $1"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
