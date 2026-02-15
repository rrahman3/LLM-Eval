# Documentation Index

This folder contains comprehensive documentation for the LLM Eval project, including issue tracking, troubleshooting guides, and technical references.

## Folder Structure

```
docs/
├── issues/                          # Issue tracking and resolution documents
│   └── ISSUE_001_Python313_...md    # Issue #001: Python 3.13 + Triton compilation
├── DIAGNOSTICS_GUIDE.md             # Technical troubleshooting and diagnostic tools
└── README.md                         # This file
```

## Quick Links

### For Project Stakeholders
- **[Issue #001 Summary](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#executive-summary)** - Problem, Solution, Impact (1 page read)
- **[Stakeholder Summary](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#stakeholder-summary)** - Management/Engineering/Operations-specific sections

### For Developers
- **[Root Cause Analysis](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#root-cause-analysis)** - Technical deep dive (4 layers of the problem)
- **[Solution Details](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#solution-implemented)** - All code changes and why they work
- **[Diagnostics Guide](DIAGNOSTICS_GUIDE.md)** - How to diagnose similar issues

### For Operations
- **[Key Changes](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#key-changes-made)** - What was modified in code/scripts
- **[Testing Procedure](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#verification--testing)** - How to verify fix is working

---

## Issue Tracking Conventions

### Issue Naming
```
ISSUE_###_[Problem_Category]_[Brief_Title].md
  ↓
  - ### = 3-digit issue number (001, 002, etc.)
  - Category = Area affected (Python313, TorchCompile, Triton, etc.)
  - Title = 2-4 words describing the problem
```

### Issue Document Sections (Standard)
1. **Executive Summary** - 2-3 sentence overview
2. **Root Cause Analysis** - Detailed technical explanation
3. **Failure Logs** - Actual error messages from each failed attempt
4. **Solution Implemented** - Code changes with explanations
5. **Impact Assessment** - Before/after analysis
6. **Lessons Learned** - What to do differently next time
7. **Stakeholder Summary** - Role-specific information

---

## Diagnostic Guide Usage

The [DIAGNOSTICS_GUIDE.md](DIAGNOSTICS_GUIDE.md) provides:

### For Quick Diagnosis
- **Error Pattern Matching Table** - Map log phrases to root causes
- **Quick Diagnosis Flowchart** - Step-by-step decision tree
- **Log Analysis Commands** - grep patterns for different errors

### For Deep Troubleshooting
- **Diagnostic Sections** - Detailed explanation of 4 failure modes
- **Verification Commands** - How to confirm fix is working
- **Prevention Checklist** - Avoid similar issues in future

---

## How to Use This Documentation

### Scenario 1: "My job is failing with a compilation error"
1. Check the [Error Pattern Matching Table](DIAGNOSTICS_GUIDE.md#error-pattern-matching-table)
2. Find your error type and root cause
3. Follow the diagnostic steps to confirm
4. Apply the recommended fix

### Scenario 2: "I need to explain this issue to leadership"
1. Share the [Executive Summary](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#executive-summary)
2. Direct them to [Stakeholder Summary](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#stakeholder-summary)
3. Provide the [Impact Assessment](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#impact-assessment) table

### Scenario 3: "I need to implement the fix"
1. Review [Key Changes Made](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#key-changes-made)
2. Verify in [Solution Implemented](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#solution-implemented)
3. Test using [Verification Commands](DIAGNOSTICS_GUIDE.md#verification-commands)

### Scenario 4: "I'm encountering a similar issue I haven't seen before"
1. Use [Log Analysis Commands](DIAGNOSTICS_GUIDE.md#log-analysis-commands) to gather evidence
2. Follow [Diagnostic Steps](DIAGNOSTICS_GUIDE.md#diagnostic-steps) for the error pattern
3. Reference [Preventing Similar Issues](DIAGNOSTICS_GUIDE.md#preventing-similar-issues) checklist

---

## Related Files in Project

### Configuration Files
- [main.py](../main.py) - Core inference code with environment variable setup (Lines 1-18)
- [run_main.sbatch](../run_main.sbatch) - SLURM script with environment exports (Lines 52-57)
- [CHANGELOG.md](../CHANGELOG.md) - Project version history and changes

### Troubleshooting Resources
- [README.md](../README.md) - General project documentation
- [TROUBLESHOOTING.md](../TROUBLESHOOTING.md) - User-facing troubleshooting guide
- [requirements.txt](../requirements.txt) - Python dependencies with pinned versions

---

## Contributing New Issues

When documenting a new issue, follow this template:

```markdown
# ISSUE #002: [Problem Title]

**Status:** [INVESTIGATING | IN_PROGRESS | RESOLVED | CLOSED]
**Severity:** [CRITICAL | HIGH | MEDIUM | LOW]
**Date Reported:** [YYYY-MM-DD]
**Date Resolved:** [YYYY-MM-DD]

---

## Executive Summary
[2-3 sentences describing the issue and impact]

## Root Cause Analysis
[Detailed technical breakdown in subsections]

## Detailed Failure Logs
[Actual error messages with analysis]

## Solution Implemented
[Code changes with explanations]

## Verification & Testing
[How to verify the fix works]

## Impact Assessment
[Before/after table and trade-offs]

## Lessons Learned
[What to do differently next time]

## Stakeholder Summary
[Management/Engineering/Operations specific info]
```

---

## Document Standards

### Markdown Formatting
- Use h1 (#) for title, h2 (##) for main sections, h3 (###) for subsections
- Use code blocks (```) for configuration, commands, and code snippets
- Use tables for comparisons and reference data
- Use bullet points for lists, numbered lists for procedures

### Technical Writing
- Start with summary/TL;DR before deep details
- Include "Why" not just "What"
- Provide code examples where applicable
- Link to related documentation
- Include troubleshooting commands with expected output

### Updates & Versioning
- Update "Last Updated" date when modifying documents
- Keep version history in CHANGELOG.md
- Don't delete old issues - mark as resolved/closed
- Use semantic versioning for project releases

---

## Support & Escalation

### If You Can't Resolve an Issue
1. Review [Diagnostics Guide](DIAGNOSTICS_GUIDE.md) - 80% of issues match known patterns
2. Check [CHANGELOG.md](../CHANGELOG.md) - Latest fixes are documented there
3. Review [Lessons Learned](issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md#lessons-learned) - Similar issues documented
4. Create new ISSUE_### document - Follow the template above

### Escalation Path
1. Try recommended diagnostic commands
2. Search existing issues for similar symptoms
3. Review alternative solutions considered
4. Escalate with: error logs + diagnostic output + environment details

---

**Last Updated:** 2026-02-14  
**Maintained By:** LLM Eval Team  
**Repository:** /users/rrahman3/llm_eval
