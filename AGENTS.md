# AGENTS.md — H800 Shared Server Rules for Codex

This project runs on a shared bare-metal H800 server. Codex must follow these rules strictly.

## 1. Project scope

The project root is the directory containing this `AGENTS.md` file.

Codex should determine the current project root before running commands:

```bash
pwd
git rev-parse --show-toplevel 2>/dev/null || true
```

The user's personal storage root is:

```text
/userdata/chenkq
```

Codex may read and modify files under `/userdata/chenkq` when necessary for the current task.

This includes:

* project source code
* scripts and configuration files
* logs and experiment outputs
* model checkpoints and weights
* datasets owned by the user
* Hugging Face and application caches
* conda or virtual environments
* temporary files
* VS Code server files
* evaluation results

Codex must not modify another user's files, shared datasets, or system-managed files.

## 2. Allowed personal paths

Files created or downloaded for the user should remain under:

```text
/userdata/chenkq
```

Recommended locations include:

```text
/userdata/chenkq/code
/userdata/chenkq/projects
/userdata/chenkq/envs
/userdata/chenkq/data
/userdata/chenkq/datasets
/userdata/chenkq/models
/userdata/chenkq/hf_cache
/userdata/chenkq/cache
/userdata/chenkq/logs
/userdata/chenkq/outputs
/userdata/chenkq/checkpoints
/userdata/chenkq/eval_results
/userdata/chenkq/tmp
/userdata/chenkq/vscode
```

Existing project-specific directory structures under `/userdata/chenkq` may continue to be used.

Large files must not be stored under:

```text
/home
/root
/usr
/opt
/tmp
```

Large files include:

* model weights
* checkpoints
* datasets
* archives
* training outputs
* large logs
* package caches
* compiled environments

## 3. File deletion rules

Codex may delete files under `/userdata/chenkq` when deletion is useful and directly related to the current task.

Examples include:

* temporary files
* failed or partial downloads
* obsolete logs
* obsolete experiment outputs
* duplicate model weights
* unused checkpoints
* local caches
* Hugging Face caches
* broken user-owned environments
* temporary archives after successful extraction
* generated intermediate files

Before deleting large, important, or potentially reusable files, Codex must first report:

1. the exact paths,
2. the approximate sizes when practical,
3. why the files should be removed.

Deletion commands must use exact paths.

Never use broad destructive commands such as:

```bash
rm -rf /userdata/chenkq/*
rm -rf /userdata/chenkq
rm -rf /userdata
rm -rf /
rm -rf *
find /userdata/chenkq -delete
```

Do not use shell globs for destructive operations unless the matched files have first been listed and verified.

## 4. Forbidden paths

Do not write to, delete from, or modify:

```text
/datasets
/home/other_users
/root
/usr
/opt
/etc
/bin
/lib
/lib64
/sbin
/var
```

Treat `/datasets` as shared read-only storage unless the user explicitly authorizes a specific operation.

Do not place user-owned models, checkpoints, logs, caches, environments, or experiment outputs in `/datasets`.

Do not store large files in `/tmp`. Use a user-owned temporary directory such as:

```text
/userdata/chenkq/tmp
```

## 5. System and sudo rules

Never run commands such as:

```bash
sudo pip install
sudo conda install
sudo apt install
sudo apt-get install
sudo apt update
sudo apt-get update
sudo bash
sudo sh
```

Do not:

* modify system Python,
* install packages into global Python,
* modify system CUDA,
* modify NVIDIA drivers,
* change global libraries,
* change system compiler toolchains,
* change system services,
* modify global shell configuration,
* alter permissions or ownership outside `/userdata/chenkq`.

If a system-level dependency appears necessary, stop and explain:

1. which dependency is missing,
2. why it is needed,
3. whether a user-space alternative exists.

Do not perform the system-level installation without explicit user approval.

## 6. Shell initialization

Before running project commands, inspect the available user initialization scripts instead of assuming a project-specific environment.

Common user scripts may include:

```bash
/userdata/chenkq/scripts/proxy_on.sh
/userdata/chenkq/scripts/proxy_off.sh
/userdata/chenkq/*_env.sh
```

If the proxy script exists and network access is required, it may be enabled with:

```bash
source /userdata/chenkq/scripts/proxy_on.sh
```

Before sourcing an unfamiliar environment script, inspect it:

```bash
sed -n '1,220p' /path/to/environment_script.sh
```

Do not automatically source environment scripts from an unrelated project.

Always change to the current project root before running project commands:

```bash
cd <current-project-root>
```

## 7. Python and environment rules

Use a project-owned conda environment or virtual environment located under `/userdata/chenkq`.

Preferred environment locations include:

```text
/userdata/chenkq/envs
/userdata/chenkq/conda_envs
/userdata/chenkq/<project>/envs
```

Before running Python, identify the intended interpreter:

```bash
which python
python --version
python -c "import sys; print(sys.executable)"
```

When a project-specific interpreter is documented, invoke it explicitly:

```bash
/path/to/project/environment/bin/python
```

Do not use:

```bash
sudo pip
sudo conda
/usr/bin/pip
/usr/local/bin/pip
system Python
```

Do not install packages until the current environment has been verified.

Use:

```bash
python -m pip install ...
```

rather than an unqualified `pip install`.

Package installations must target only the user-owned project environment.

Before making significant environment changes, record:

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
conda info --envs 2>/dev/null || true
```

Do not recreate or delete an existing environment unless the task requires it and the user has been informed.

## 8. Setup script safety

Before running any setup, installation, bootstrap, or environment script, inspect it for system-level commands:

```bash
grep -nE "sudo|apt-get|apt |yum|dnf|pacman|systemctl|chown|chmod -R|rm -rf" <script>
```

Do not execute scripts containing system package installation or system-wide modification commands.

If both a normal setup script and a user-only variant exist, use the user-only variant.

Examples of acceptable naming include:

```text
setup_user.sh
setup_useronly.sh
install_local.sh
bootstrap_user_env.sh
```

The filename alone is not sufficient. Inspect the script before executing it.

## 9. GPU rules

Before any GPU-related operation, run:

```bash
nvidia-smi
```

GPU-related operations include:

* training
* evaluation
* inference
* model serving
* vLLM
* distributed workers
* simulator servers using GPU rendering
* CUDA compilation tests
* GPU memory diagnostics

Codex must know which GPU IDs are authorized before starting a GPU process.

If the user has already specified the allowed GPU IDs in the current task, do not ask again.

Every GPU command must explicitly set:

```bash
CUDA_VISIBLE_DEVICES=<allowed-gpu-ids>
```

Example:

```bash
CUDA_VISIBLE_DEVICES=6,7 python train.py
```

Never:

* occupy all GPUs by default,
* select GPUs based only on apparent availability,
* kill another user's GPU process,
* reset a GPU,
* start an unbounded GPU job,
* start a GPU job without an explicit device assignment.

Before launching, report:

1. the command,
2. the GPU IDs,
3. the expected log path,
4. whether the job is foreground or background.

## 10. Distributed training rules

Before distributed training, verify:

```bash
nvidia-smi
echo "$CUDA_VISIBLE_DEVICES"
df -h /dev/shm
ulimit -n
```

Use explicit process counts matching the assigned GPUs.

Examples:

```bash
CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 ...
```

Do not assume:

* the number of available GPUs,
* the correct NCCL interface,
* a free rendezvous port,
* that all assigned GPUs have equal free memory.

Use a user-owned and task-specific log directory.

Do not solve hangs merely by increasing NCCL timeout. First inspect:

* rank imbalance,
* blocked data workers,
* simulator timeouts,
* dead Ray actors,
* failed subprocesses,
* inconsistent batch sizes,
* mismatched collective calls.

## 11. Long-running jobs

Long-running jobs must run inside `tmux` or `screen`.

Examples include:

* training
* evaluation over large datasets
* model serving
* data preprocessing
* downloads
* extraction of large archives
* simulator servers
* multi-hour conversion jobs

Logs should be stored under a user-owned directory such as:

```text
/userdata/chenkq/logs
```

or a project-specific equivalent under `/userdata/chenkq`.

Use descriptive session names and log filenames.

Example:

```bash
tmux new-session -d -s project_train \
  "CUDA_VISIBLE_DEVICES=6,7 bash scripts/train.sh \
  > /userdata/chenkq/logs/project_train.log 2>&1"
```

After starting a background job, report:

```text
tmux or screen session name
PID when available
GPU IDs
log file
command
```

Do not run long jobs directly in a fragile SSH foreground session.

Do not silently start background jobs.

## 12. Process management

Before stopping a process, inspect it:

```bash
ps -fp <pid>
```

For GPU processes, also inspect:

```bash
nvidia-smi
```

Only stop processes that clearly belong to the user and the current task.

Prefer graceful termination:

```bash
kill <pid>
```

Wait and inspect before using:

```bash
kill -9 <pid>
```

Never use broad commands such as:

```bash
pkill -9 python
killall python
pkill -f train
```

unless the exact matched processes have first been listed and confirmed.

Do not stop another user's process.

## 13. Data, model, and output placement

Project data, models, caches, and outputs should be kept in separate user-owned directories.

Recommended categories:

```text
source code:       /userdata/chenkq/code or project root
datasets:          /userdata/chenkq/data or /userdata/chenkq/datasets
models:            /userdata/chenkq/models
Hugging Face cache:/userdata/chenkq/hf_cache
checkpoints:       /userdata/chenkq/checkpoints
logs:              /userdata/chenkq/logs
outputs:           /userdata/chenkq/outputs
evaluation:        /userdata/chenkq/eval_results
temporary files:   /userdata/chenkq/tmp
```

When the repository expects large files inside the source tree, prefer symbolic links to their user-owned storage locations.

Before replacing or recreating a symbolic link, inspect it:

```bash
ls -ld <path>
readlink -f <path>
```

Do not overwrite a real directory with a symbolic link without first checking its contents.

## 14. Disk and shared-memory checks

Before and after major data, model, environment, or training operations, run:

```bash
df -h /userdata
df -h /dev/shm
du -sh <relevant-project-path> 2>/dev/null || true
find /userdata/chenkq -user root | head
nvidia-smi
```

Major operations include:

* downloading or extracting datasets,
* downloading model weights,
* building environments,
* starting distributed training,
* generating large checkpoints,
* deleting large files,
* moving large directories.

If root-owned files appear under `/userdata/chenkq`, stop and report their exact paths.

Do not automatically run recursive `chown` unless the user explicitly requests an ownership repair.

## 15. Cache management

Caches must stay under `/userdata/chenkq`.

When relevant, configure variables such as:

```bash
export HF_HOME=/userdata/chenkq/hf_cache
export HUGGINGFACE_HUB_CACHE=/userdata/chenkq/hf_cache/hub
export TRANSFORMERS_CACHE=/userdata/chenkq/hf_cache/transformers
export TORCH_HOME=/userdata/chenkq/cache/torch
export XDG_CACHE_HOME=/userdata/chenkq/cache
export TMPDIR=/userdata/chenkq/tmp
```

Use project-specific cache directories when multiple projects could conflict.

Do not redirect caches into another project's environment without checking compatibility.

Do not delete a shared user cache merely because one project encounters a corrupted file. Identify the exact affected cache entry first.

## 16. Network and proxy rules

Enable the user's proxy only when external network access is required.

Before changing proxy variables, inspect the current state:

```bash
env | grep -i proxy || true
```

Prefer the user's existing proxy scripts instead of hardcoding proxy ports.

Do not expose access tokens, API keys, passwords, or private URLs in:

* source files,
* Git commits,
* logs,
* terminal output,
* screenshots,
* issue reports.

Redact secrets when reporting command output.

Do not commit `.env`, token files, credentials, private keys, or authentication caches.

## 17. Git rules

Before modifying code, inspect:

```bash
git status --short
git branch --show-current
git remote -v
```

Do not discard existing uncommitted changes.

Do not run destructive Git commands such as:

```bash
git reset --hard
git clean -fd
git clean -fdx
git checkout -- .
git restore .
```

without explicit user authorization and a prior explanation of what will be lost.

Prefer small, focused changes.

Do not reformat unrelated files.

Do not modify generated files unless necessary.

Do not commit:

* model weights,
* checkpoints,
* datasets,
* caches,
* large outputs,
* logs,
* credentials.

Before committing, inspect:

```bash
git status --short
git diff --stat
git diff
```

Do not push, force-push, merge, rebase, or open a pull request unless the user explicitly requests it.

## 18. Coding behavior

Before editing code, Codex should briefly report:

1. which files will be read,
2. which files are expected to be modified,
3. which commands will be run,
4. whether the task touches GPUs,
5. whether the task touches datasets,
6. whether the task touches caches,
7. whether the task touches model weights or checkpoints,
8. whether the task changes an environment.

Prefer:

* small changes,
* reversible changes,
* explicit configuration,
* project-local scripts,
* dry runs,
* smoke tests before full jobs.

Do not:

* reformat unrelated files,
* rename project structure unnecessarily,
* replace working code wholesale when a focused patch is sufficient,
* silently alter training hyperparameters,
* silently change dataset paths,
* silently change GPU assignments.

## 19. Testing rules

Start with the smallest meaningful test.

Recommended order:

```text
syntax or import check
single-function test
CPU smoke test where possible
single-sample test
short GPU smoke test
small-batch test
full job
```

For GPU smoke tests, use explicit GPUs and short limits such as:

* one or two batches,
* one or two optimizer steps,
* reduced rollout count,
* reduced sequence length,
* reduced dataset subset,
* checkpoint saving enabled,
* validation disabled unless required.

A successful process exit alone is not sufficient. Inspect relevant outputs such as:

* loss values,
* gradient norms,
* parameter changes,
* generated samples,
* checkpoint files,
* expected metrics,
* error logs.

## 20. Reproducibility

For training and evaluation jobs, record when applicable:

```text
Git commit or working-tree diff
configuration file
command line
random seed
GPU IDs
Python interpreter
environment name
dataset paths
model path
output path
log path
start time
```

Avoid editing a configuration file in place for every experiment.

Prefer creating named experiment configurations or explicit command-line overrides.

Do not overwrite a previous experiment directory unless the user explicitly requests it.

## 21. Error handling

When a command fails:

1. preserve the original error,
2. inspect logs and exit codes,
3. identify whether the failure is code-, environment-, data-, GPU-, storage-, network-, or permission-related,
4. make the smallest justified correction,
5. rerun a reduced test.

Do not repeatedly rerun a failing long job without changing or diagnosing anything.

Do not hide errors by:

* increasing timeouts without diagnosis,
* suppressing stderr,
* disabling validation blindly,
* skipping failed samples silently,
* catching every exception without logging it.

## 22. Project-specific configuration

Project-specific details should be documented separately or added below this section.

Examples include:

```text
project root
required Python interpreter
environment initialization script
dataset paths
model paths
cache paths
training entry point
evaluation entry point
allowed GPU IDs
expected output directories
special simulator requirements
```

Do not assume details from an older project apply to the current project.

Before using a path, environment, script, model, or dataset from another project, verify that it belongs to the current task.

## 23. Current objective

The current objective is to work safely and reproducibly on the repository containing this `AGENTS.md` file.

Codex should:

```text
understand the current repository
identify its actual environment and data dependencies
make focused code changes
run minimal verification first
use only explicitly authorized GPUs
keep all large user-owned files under /userdata/chenkq
respect the shared H800 server and other users
```

Project-specific goals should be taken from the current user request, repository documentation, configuration files, and task context—not from previous projects.
