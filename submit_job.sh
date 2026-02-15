#!/bin/bash
# Helper script for submitting and managing SLURM jobs

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Create logs directory
mkdir -p logs

show_help() {
    echo "🚀 Qwen Inference Job Manager"
    echo "=============================="
    echo ""
    echo "Usage: ./submit_job.sh [option]"
    echo ""
    echo "Options:"
    echo "  main       - Submit main.py inference job"
    echo "  benchmark  - Submit benchmark.py job"
    echo "  examples   - Submit advanced_examples.py job"
    echo "  status     - Check status of your jobs"
    echo "  logs       - Show latest log file"
    echo "  cancel     - Cancel all your jobs"
    echo "  help       - Show this help message"
    echo ""
}

submit_main() {
    echo -e "${BLUE}📤 Submitting main.py job...${NC}"
    JOB_ID=$(sbatch run_main.sbatch | awk '{print $4}')
    echo -e "${GREEN}✅ Job submitted with ID: $JOB_ID${NC}"
    echo "   Monitor with: squeue -j $JOB_ID"
    echo "   View logs: tail -f logs/qwen_inference_${JOB_ID}.out"
}

submit_benchmark() {
    echo -e "${BLUE}📤 Submitting benchmark.py job...${NC}"
    JOB_ID=$(sbatch run_benchmark.sbatch | awk '{print $4}')
    echo -e "${GREEN}✅ Job submitted with ID: $JOB_ID${NC}"
    echo "   Monitor with: squeue -j $JOB_ID"
    echo "   View logs: tail -f logs/qwen_benchmark_${JOB_ID}.out"
}

submit_examples() {
    echo -e "${BLUE}📤 Submitting advanced_examples.py job...${NC}"
    if [ -f "run_examples.sbatch" ]; then
        JOB_ID=$(sbatch run_examples.sbatch | awk '{print $4}')
        echo -e "${GREEN}✅ Job submitted with ID: $JOB_ID${NC}"
        echo "   Monitor with: squeue -j $JOB_ID"
        echo "   View logs: tail -f logs/qwen_examples_${JOB_ID}.out"
    else
        echo -e "${RED}❌ run_examples.sbatch not found${NC}"
    fi
}

check_status() {
    echo -e "${BLUE}📊 Checking job status...${NC}"
    echo ""
    squeue -u $USER
}

show_logs() {
    echo -e "${BLUE}📄 Latest log files:${NC}"
    echo ""
    ls -lt logs/*.out 2>/dev/null | head -5
    echo ""
    echo "To view a log file: tail -f logs/filename.out"
}

cancel_jobs() {
    echo -e "${RED}🛑 Cancelling all your jobs...${NC}"
    scancel -u $USER
    echo -e "${GREEN}✅ All jobs cancelled${NC}"
}

# Main logic
case "$1" in
    main)
        submit_main
        ;;
    benchmark)
        submit_benchmark
        ;;
    examples)
        submit_examples
        ;;
    status)
        check_status
        ;;
    logs)
        show_logs
        ;;
    cancel)
        cancel_jobs
        ;;
    help|--help|-h|"")
        show_help
        ;;
    *)
        echo -e "${RED}❌ Unknown option: $1${NC}"
        echo ""
        show_help
        exit 1
        ;;
esac
