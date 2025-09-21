#!/bin/bash
set -euo pipefail

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${YELLOW}🚀 Setting up Newsies development environment...${NC}"

# Check for required tools
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${YELLOW}⚠️  $1 is not installed. Please install it and try again.${NC}"
        exit 1
    fi
}

# Check for required tools
echo -e "${GREEN}🔍 Checking required tools...${NC}"
for cmd in git python3 pip3; do
    check_command $cmd
done

# Install Python dependencies
echo -e "\n${GREEN}📦 Installing Python dependencies...${NC}
pip3 install -r requirements-dev.txt

# Set up pre-commit hooks
echo -e "\n${GREEN}🔧 Setting up pre-commit hooks...${NC}
pip3 install pre-commit
pre-commit install

# Run pre-commit on all files
echo -e "\n${GREEN}🔍 Running pre-commit on all files...${NC}
pre-commit run --all-files || true

echo -e "\n${GREEN}✅ Setup complete! You're ready to start developing Newsies!${NC}"
echo -e "\nNext steps:"
echo -e "1. Configure your environment variables in .env"
echo -e "2. Run 'make test' to run the test suite"
echo -e "3. Check out CONTRIBUTING.md for development guidelines\n"
