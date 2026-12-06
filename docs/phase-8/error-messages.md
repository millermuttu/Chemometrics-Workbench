# Error messages audit (#420)

`DESIGN_BRIEF.md` §8 says a failure must give a specific message, never a stack trace, and must name the file or setting at fault. This audit checked every message that can reach a user against that rule.

## What was read

The audit read 452 raise sites in `src/chemometrics_workbench/`, plus the frontend's own messages:

- the HTTP errors in `api.py`;
- `ExecutorError` and the kernels' `ValueError`s, which reach the user through a job;
- the readers' refusals;
- the project and database errors;
- the Pydantic validators in `models.py`, which reach the user through the inspector and pipeline saves.

## What was already right

Most messages already met the rule. They name the node, file, column or value, and usually say what to do:

- **Runs.** The executor wraps every kernel error as `node '<id>' (<kind>) failed: <the kernel's sentence>`, so a failed run always names its node. The kernels' own sentences name the parameter and the value: "12 components were asked of a matrix of rank 6 … reduce n_components, or add samples or variables."
- **Imports.** The readers name the file and the line.
- **Projects.** The project errors name the path.

## What was not checked as user-facing

Two kinds of message were not rewritten, because a user cannot reach them:

- Messages that guard internal consistency, such as "X has 8 rows and codes has 7" or "LDA has not been fitted". These signal a bug, not something the user did.
- Messages for inputs the schema already refuses before the kernel sees them.

## Rewritten

Each rewritten message is raised through its real path by a test in `tests/test_api.py` or `tests/test_server.py`, which asserts that the named value and the remedy appear.

| Where | Before | After |
|---|---|---|
| Savitzky–Golay, moving average and median window (`models.py`) | window_length must be odd | window_length must be odd, and 10 is even: use 9 or 11. |
| Savitzky–Golay (`models.py`) | polyorder must be less than window_length | polyorder must be less than window_length, and 5 is not below 5: lower polyorder, or widen the window. |
| Savitzky–Golay (`models.py`) | deriv cannot exceed polyorder | deriv cannot exceed polyorder: derivative 2 needs polyorder 2 or more, and it is 1. |
| Range selection (`models.py`) | start must be less than end | start must be less than end, and 1000 is not below 900: swap them, or widen the range. |
| Variable selection (`models.py`) | variable positions are counted from 0 | variable positions are counted from 0, so -1 is not one. |
| Pipeline save (`models.py`) | node ids must be unique | node ids must be unique, and 'centre' appears more than once: rename or remove the copy. |
| Pipeline save (`api.py`) | the pipeline's source node names a dataset version this project does not hold. | … Point it at a dataset in the outline, or import the file again. |
| Run or result on a pipeline whose dataset was deleted (`api.py`) | the pipeline's dataset is not in this project. | … Import the file again, or start a pipeline on a dataset it does have. |
| Results, outliers, coefficients, bootstrap, contributions, export and save model asked of an unrun node, 8 places (`api.py`) | node 'pca_new' has no fitted result yet. | node 'pca_new' has no fitted result yet. Run the pipeline. |
| Excluding samples (`project.py`) | an exclusion names no samples. | an exclusion names no samples: tick at least one sample to exclude. |
| Changing column roles (`project.py`) | the roles chosen are the roles the columns already have. | … change at least one role, or cancel. |

## Left as they are

- **"pipeline needs at least one source node"** (`models.py`). Every node but a source needs an input, and an empty pipeline is refused for its length first, so no request can reach this message.
- **The frontend's own fallbacks**: "The request failed.", "The save failed.", "The download failed." and the like. They appear only when something other than an `Error` is thrown. Every API failure arrives as an `ApiError` carrying the server's sentence, which is what is shown.
