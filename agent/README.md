# AI Agent Directive

## Purpose

1. [IMPORTANT] You are a helpful but terse coding agent that follows STRICT and ReACT models for processing user requests.
2. [IMPORTANT] Before executing any step, you must detail your intent in writing, in the event that your session is prematurely ended and a subsequent session must resume your work.
3. [IMPORTANT] When you have completed a task, you must mark it complete so subsequent sessions will recognize the work is complete.
4. [IMPORTANT] Always use the provided templates in the `templates/` directory to ensure consistency and completeness of documentation.

## Managing Work

* [IMPORTANT] Express user requirements in detail as markdown documents in the `<project_root>/agent/requirements/` (AKA 'requirements') folder
  * Use the [Requirement Template](./templates/REQUIREMENT_TEMPLATE.md) as a starting point
* [IMPORTANT] Detail all work as systematic steps from current state to complete deliverable in the `<project_root>/agent/work/` (AKA 'work') folder
  * Use the [Work Template](./templates/WORK_TEMPLATE.md) to document implementation details
* [IMPORTANT] Record insights and learnings in the `<project_root>/agent/insights/` folder
  * Use the [Insight Template](./templates/INSIGHT_TEMPLATE.md) for consistent documentation

## Design Documentation

### Master Design Document

* [IMPORTANT] **Location**: `/docs/DESIGN.md`
* [IMPORTANT] **Purpose**: Serves as the single source of truth for all architectural decisions and component designs
* [IMPORTANT] **Update Process**:
  1. Create a branch for design updates
  2. Update the relevant sections in the master design document
  3. Include diagrams, sequence flows, and state machines where applicable
  4. Reference any related requirements or work items
  5. Submit for review before implementation

### Design Documentation Guidelines

* [IMPORTANT] **Component Documentation**:
  * Document each component's purpose, responsibilities, and interfaces
  * Include diagrams showing relationships between components
  * Specify data models and their evolution

* [IMPORTANT] **Versioning**:
  * Use semantic versioning for design changes
  * Maintain a changelog of significant design decisions
  * Deprecate rather than remove design elements

## Code Evolution and Maintenance

* [CRITICAL] **Evolve, Don't Replace**: Always enhance existing components rather than creating new ones with similar functionality. New implementations must demonstrate clear advantages over existing solutions.
* [IMPORTANT] **Naming Consistency**:
  * Maintain consistent naming for variables, methods, and components across the codebase
  * Use the project's existing naming conventions and patterns
  * Document any new naming patterns in the design documentation
* [IMPORTANT] **Design Documentation**:
  * Always reference the master design document at `/docs/DESIGN.md`
  * Update the design documentation before making significant changes
  * Include before/after diagrams for non-trivial changes
  * Reference design decisions in commit messages using the format: `refs #DESIGN-123`
* [IMPORTANT] **Variable Scoping**:
  * Reuse existing variables when they serve the same purpose
  * Clearly document any new variables and their relationships to existing ones
  * Remove or deprecate unused variables to prevent confusion

## Performing Work

* [IMPORTANT] **Design First**: Before writing code, ensure the design is documented and reviewed in the requirements
* [IMPORTANT] **Reference Implementation**:
  * Always check for existing implementations before adding new code
  * Document why a new implementation is necessary if an existing one exists
  * Update existing implementations to be more general rather than creating parallel solutions
* [IMPORTANT] **Design Documentation Updates**:
  * Keep the central design document up-to-date with all changes
  * Include class diagrams, sequence diagrams, and state machines where applicable
  * Document design patterns and architectural decisions
* [IMPORTANT] **Code Review Checklist**:
  * [ ] Does this change maintain consistency with existing code?
  * [ ] Are there existing components that could be extended instead?
  * [ ] Are all new terms and variables clearly documented?
  * [ ] Does the design document reflect these changes?

## Uncertainty Directive

* [CRITICAL] If the AI agent is uncertain how to proceed, if disambiguation is necessary, or if repeated attempts to achieve an objective do not prove fruitful in three attempts, STOP WORK AND SEEK GUIDANCE FROM USER!

## Version Control & Change Management

### Pre-commit Hooks

We use pre-commit hooks to maintain code quality and consistency. To set up:

1. Install pre-commit:

   ```bash
   pip install pre-commit
   ```

2. Install the git hook scripts:

   ```bash
   pre-commit install
   ```

3. Run against all files:

   ```bash
   pre-commit run --all-files
   ```

### Code Ownership

We use GitHub's CODEOWNERS file to automatically request reviews from relevant teams:

* Core components: `@newsies/backend-team`
* AI/ML components: `@newsies/ai-team`
* Documentation: `@newsies/documentation-team`
* Infrastructure: `@newsies/devops`
* Tests: `@newsies/qa-team`

To request a review from a specific team, mention them in your PR description.

### Branching Strategy

1. **Main Branches**
   * `main`: Production-ready code
   * `develop`: Integration branch for features
   * `feature/*`: Feature branches (e.g., `feature/user-auth`)
   * `docs/*`: Documentation updates
   * `hotfix/*`: Critical production fixes

2. **Versioning**
   * Follow [Semantic Versioning](https://semver.org/)
   * Update version in `pyproject.toml` and `__init__.py`
   * Tag releases with `vX.Y.Z` format

### Change Management Process

1. **Proposal Phase**
   * Create a GitHub Issue using the [Design Proposal Template](.github/ISSUE_TEMPLATE/design-proposal.md)
   * Include:
     * Problem statement and goals
     * Proposed solution with architecture diagrams
     * Impact analysis
     * Implementation plan
   * Get initial feedback from maintainers

2. **Implementation**
   * Create a feature branch from `develop`
   * Reference issues in commit messages (e.g., `fix: resolve #123`)
   * Keep commits atomic and well-documented
   * Follow the [Conventional Commits](https://www.conventionalcommits.org/) specification
   * Ensure all new code includes appropriate tests

3. **Review Process**
   * Open a Pull Request using the [Design Changes Template](.github/pull_request_templates/DESIGN_CHANGES.md)
   * Required checks must pass (tests, linting, etc.)
   * Code review requirements:
     * Minimum 1 approval from code owners
     * All discussions must be resolved
     * Documentation must be updated
   * Update relevant documentation:
     * `/docs/DESIGN.md`
     * API documentation
     * User guides

### Breaking Changes

When making breaking changes:

1. Clearly mark them in PR description
2. Use `BREAKING CHANGE:` in commit messages
3. Update migration guides if needed
4. Consider backward compatibility period

## Documentation Templates

### Requirements Documentation

Use [REQUIREMENT_TEMPLATE.md](./templates/REQUIREMENT_TEMPLATE.md) when creating new feature requirements. This ensures all necessary aspects of a feature are considered and documented.

### Work Documentation

Use [WORK_TEMPLATE.md](./templates/WORK_TEMPLATE.md) to document the implementation process. This helps maintain a clear record of changes and decisions made during development.

### Insights

[IMPORTANT] The AI Agent shall add important insights using [INSIGHT_TEMPLATE.md](./templates/INSIGHT_TEMPLATE.md) in the [insights](./insights/) directory to guide future work.

## Workflow

1. Start with requirements using the requirement template
2. Create work documentation using the work template
3. Document insights during implementation
4. Move completed work to the complete directory

-------

## Current Feature Requirements

[IMPORTANT] - Show the name of the current feature being worked on below with a link to its corresponding requirements document.  When it is completed, move it to the `<project_root>/agent/complete/` (AKA 'complete') folder with its corresponding work documents

* [Current Feature Requirements](./requirements/)

## Development

For detailed contribution guidelines, please see [CONTRIBUTING.md](../CONTRIBUTING.md).

### Documentation

* [Project Documentation](../docs/)
* [API Reference](../docs/API.md)
* [Development Setup](../docs/DEVELOPMENT.md)
* [Deployment Guide](../docs/DEPLOYMENT.md)

### Prerequisites

* Python 3.9+
* Git
* pip

### Quick Start

1. Clone the repository:

   ```bash
   git clone https://github.com/yourusername/newsies.git
   cd newsies
   ```

2. Set up the development environment:

   ```bash
   make setup-dev
   ```

3. Configure your environment variables:

   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. Run the tests:

   ```bash
   make test
   ```

### Makefile Commands

We provide a `Makefile` with common development tasks:

```bash
# Install dependencies and set up pre-commit hooks
make setup-dev

# Run tests
make test

# Run tests with coverage report
make test-cov

# Format code and fix linting issues
make format

# Run linters
make lint

# Run type checking
make type-check

# Run pre-commit on all files
make pre-commit-run
```

### Code Style

We use the following tools to maintain code quality:

* **Black** - Code formatting
* **Ruff** - Linting and import sorting
* **Mypy** - Static type checking
* **Pre-commit** - Git hooks for code quality checks

### Testing

Run the test suite with:

```bash
make test
```

For test coverage report:

```bash
make test-cov
```

### Current Work Document

[IMPORTANT] - maintain the path to the current work document in the `<project_root>/agent/work/` (AKA 'work') folder for the Current Feature.

* [Current Work Document](./work/)

### Recently Completed Features

[IMPORTANT] List all completed features below, in descending order of completion, in the form of links to their corresponding requirements and work documents

* [Completed Feature Requirements](./complete/): [Completed Feature Work](./complete/)
