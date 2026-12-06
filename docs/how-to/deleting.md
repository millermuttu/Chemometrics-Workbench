# Delete and rename

Runs, saved models and dataset versions can be deleted from the outline. Runs can also be renamed there.

## Rename a run

A run is named by its number, such as "Run 3", with its headline result beside it. To give it a name of your own:

1. Choose the pencil beside it in the outline (**Rename Run 3**).
2. Type the name.
3. Press **Enter** to keep it, or **Escape** to leave it as it was.

The name is used wherever the run is named: in the outline, in the run's own view, in a run comparison and in the notice when a run finishes.

## Delete something

Each run, model and version in the outline has a bin. Choosing it asks first, and says what will go:

- **A run.** Its record goes, and so do the results that no other run and not the pipeline still read.
- **A saved model.** Its registry entry and its artifact file go.
- **A dataset version.** Its record goes, and so does its array, unless another version shares it. If it is the dataset's only version, the dataset goes with it.

**A deletion cannot be undone.** A tab showing what was deleted closes.

## Old runs are deleted for you

Every press of **Run pipeline** records a run. So that the list does not grow without end, a project keeps its latest **20** unnamed runs. When a run finishes, older unnamed runs past that number are deleted, together with results that nothing else reads.

Some runs are never deleted this way, and do not count towards the 20:

- **a run you have named.** Renaming a run is how you keep it;
- **a run a saved model came from;**
- **a run that is still queued or running.**

To change the number, edit **Keep latest N unnamed runs** under the runs in the outline. A lower number takes effect when the next run finishes.

A run keeps its number when older runs are deleted, and a new run is numbered after the newest.

## When a deletion is refused

A dataset version that is still in use cannot be deleted. The message names everything that uses it, and each one says what to do, for example:

> tecator_raw v1 cannot be deleted: the pipeline's Source reads it; point the Source at another version first.

A version is in use when:

- **the pipeline's Source reads it.** Point the Source at another version first, from that version's Dataset view;
- **a saved model was fitted on it.** Delete the model first, if you no longer need it;
- **another version is derived from it**, for example by excluding samples or changing a column's role. Delete the derived version first.

A run that is still queued or running cannot be deleted either. Cancel it, or let it finish, first.

A run a saved model came from cannot be deleted while the model exists. The message names the model, for example:

> this run cannot be deleted: saved model 'pls 5 lv' came from it. Delete the model first.
