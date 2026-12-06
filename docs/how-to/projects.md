# Create, open and switch projects

A project is a folder. It holds everything one piece of work needs:

- `project.db`, the record of its datasets, pipeline, runs and models;
- `arrays/`, the imported and processed spectra;
- `results/`, what each run computed.

Copy the folder and you have copied the project. Nothing about it is kept anywhere else, except a list of the projects you have opened recently.

## Where a project lives

The first time the workbench starts, it creates a project called **default**. It lives in `.config/chemometrics-workbench/projects/default` under your home folder, on every system. On Linux, `$XDG_CONFIG_HOME` moves it if you have set that variable.

Any other project lives wherever you create it.

## The project menu

The project's name, at the top left of the header, is a menu. It lists your other recent projects, most recently opened first, each with its folder, followed by **New project…** and **Open folder…**.

Pick a recent project to switch to it. The switch happens in place; the workbench does not restart. A recent project whose folder has gone is marked **missing** and cannot be picked.

## Create a project

1. Choose **New project…** from the project menu.
2. Browse to the folder that should hold it. Double-click a folder to go into it, and use **Up one folder** to go back up. You can also type a path in full into **Folder**.
3. Give it a **Name**. If you leave the name empty, the folder's name is used.
4. Choose **Create**.

The folder must be empty or not yet exist. A folder that already holds a project is refused, with a suggestion to open it instead, and so is a folder that holds other files.

The new project opens empty, and offers to import a file or open an example dataset.

## Open a project

1. Choose **Open folder…** from the project menu.
2. Browse to the folder, or type its path. Folders that already hold a project are marked **project**.
3. Choose **Open**.

A folder that holds no project is refused, because it has no `project.db`. Choose the folder a project was created in, or use **New project…**.

## What is remembered

Each project remembers its own layout:

- the tabs you had open, and which one was in front;
- the outline's and inspector's widths, and whether each is hidden.

Switching projects puts back the other project's layout. A tab whose dataset, run or model has since been deleted is not reopened. The theme is yours rather than a project's, so it stays as you set it.
