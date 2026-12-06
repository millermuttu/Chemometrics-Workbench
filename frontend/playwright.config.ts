import { existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import { defineConfig } from "@playwright/test";

/** The walkthrough that is Phase 1.1's exit criterion (#50) grows out of these.
 *
 * They ran against `stub/server.py` until #89 deleted it. They now run against
 * the real application - `chemometrics_workbench.server`, serving the built
 * bundle behind its token, exactly as the packaged application does. A Vite
 * preview server would test a page that talks to nothing.
 *
 * Three servers, because a project is a directory and a state is a project.
 * The stub reached its states through query parameters, which meant one server
 * could be anything on request; a real server is whatever its project holds, so
 * a starting state is now a seeded directory:
 *
 * - **8765 `seeded`** - the imported dataset and the artboard's four-branch
 *   pipeline with every node run. Everything that reads: the shell, spectra,
 *   results, the inspector, the canvas.
 * - **8766 `empty`** - a project with nothing in it. The empty state, and the
 *   imports, which are the tests that change the project they run in.
 * - **8767 `runs`** - the same pipeline plus a branch that cannot be fitted,
 *   and *nothing executed*. Runs really run here, so they can really be
 *   watched, cancelled and failed. Kept apart from 8765 because a failed run
 *   is remembered by the job table and would follow every later test, and
 *   because a pipeline whose arrays are all cached has no work to cancel.
 *
 * Each server seeds its own project and then serves it, in one process: the
 * seed script's `--serve`. Each directory is recreated every run, because one
 * left over from a previous run carries its arrays and its edits.
 */

/** Where the seeded projects go.
 *
 * `os.tmpdir()` rather than `/tmp`, because this runs on Windows too, and the
 * removal is `--fresh` inside the seed script rather than an `rm -rf` here for
 * the same reason: the command is handed to whatever shell the platform has,
 * and `cmd.exe` has neither.
 */
const ROOT = path.join(os.tmpdir(), "chemometrics-e2e");

/** Seed the project, then serve it - in one process, with no shell operator.
 *
 * This used to be `<seed> && uv run python -m ...server`. One command rather
 * than two joined by a shell operator, and the directory is not on the command
 * line either - it comes from `CHEMOMETRICS_PROJECT` below, which is the
 * variable the server reads anyway, so the two cannot disagree about which
 * project is open.
 */
/** The interpreter: the environment `uv sync` already made.
 *
 * `uv run` would work too - it is what this used to say. Calling the
 * interpreter directly keeps four simultaneous starts from each re-checking
 * the same environment, which is work nobody needs four times, and it takes
 * uv out of the path between Playwright and a server it is waiting on. Falls
 * back to `uv run python` when there is no `.venv`, which is the case on a
 * checkout nobody has synced yet.
 */
const VENV_BIN = process.platform === "win32" ? "Scripts" : "bin";
const VENV_PYTHON = process.platform === "win32" ? "python.exe" : "python";
const PYTHON = existsSync(path.join(import.meta.dirname, "..", ".venv", VENV_BIN, VENV_PYTHON))
  ? path.join(".venv", VENV_BIN, VENV_PYTHON)
  : "uv run python";

const serve = (name: string, port: string, mode: string) => ({
  // From the repository root, because that is where the environment is.
  command: [PYTHON, "tests/seed_e2e.py --serve --fresh", mode].filter(Boolean).join(" "),
  cwd: "..",
  url: `http://127.0.0.1:${port}/`,
  env: {
    CHEMOMETRICS_PROJECT: path.join(ROOT, name),
    CHEMOMETRICS_CONFIG_HOME: path.join(ROOT, "config"),
    WORKBENCH_PORT: port,
    WORKBENCH_TOKEN: "e2e-token",
    WORKBENCH_BUNDLE: path.join("frontend", "dist"),
  },
  // Never reuse: a server left running from a development session holds a
  // different token and a project someone has been editing, and the failure
  // would look like a broken application.
  reuseExistingServer: false,
  // Generous because this seeds a project through the kernels before the
  // server starts, and a Windows runner is slower at all of it than the
  // machine this was written on.
  timeout: 420_000,
});

export default defineConfig({
  testDir: "./e2e",
  // On a runner: the `github` reporter, which turns each failure into a
  // workflow annotation carrying the message and the line it failed on. A
  // three-platform matrix is worth little if the machine that failed is not
  // the machine anyone can read, and an exit code is not a finding. The HTML
  // report and the trace are uploaded beside it for whoever wants to step
  // through it.
  reporter: process.env.CI
    ? [["github"], ["list"], ["html", { open: "never" }]]
    : [["list"], ["html", { open: "never" }]],
  // One at a time: the four servers are four projects on disk, and a test that
  // presses Run changes what a parallel test would read.
  workers: 1,
  // A stray `.only` greens the suite by running one test of thirty-four, and
  // it looks exactly like a pass. On a runner that is a failure.
  forbidOnly: Boolean(process.env.CI),
  // No retries, deliberately: a green check should mean the suite passed, not
  // that it passed within three attempts. Every flake this suite has had was
  // an assertion about a frame of a live run rather than about what the run
  // leaves behind, and the fix for that is the assertion. `runs.spec.ts` says
  // which claims belong here and which belong to `tests/test_jobs.py`.
  retries: 0,
  use: {
    baseURL: "http://127.0.0.1:8765",
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    // No GPU: the container this runs in has no usable one, and chromium takes
    // the whole browser down rather than falling back on its own.
    launchOptions: { args: ["--disable-gpu"] },
  },
  projects: [
    {
      name: "seeded",
      testIgnore: /(empty|runs|walkthrough|docs-examples|docs-classification|docs-validation|docs-comparison|exit-run)\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8765" },
    },
    { name: "empty", testMatch: /empty\.spec\.ts/, use: { baseURL: "http://127.0.0.1:8766" } },
    { name: "runs", testMatch: /runs\.spec\.ts/, use: { baseURL: "http://127.0.0.1:8767" } },
    {
      // #50's exit criterion starts from a project with nothing in it and
      // imports into it, so it cannot share one with anything - `empty` leaves
      // a dataset behind, and the walkthrough would find it.
      name: "walkthrough",
      testMatch: /walkthrough\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8768" },
    },
    {
      // The worked examples' screenshots (#237): a project with nothing in it,
      // built up the way docs/examples/ tells a reader to, so each picture is
      // the screen the page describes.
      name: "examples",
      testMatch: /docs-examples\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8769" },
    },
    {
      // The classification example's (#288), on a project of its own: the
      // Tecator examples' project already holds a dataset and a pipeline.
      name: "classification",
      testMatch: /docs-classification\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8770" },
    },
    {
      // The validation example's (#340): the raw meat set, its own project.
      name: "validation",
      testMatch: /docs-validation\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8771" },
    },
    {
      // The model comparison example's (#382): Tecator again, its own project.
      name: "comparison",
      testMatch: /docs-comparison\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8772" },
    },
    {
      // Phase 8's exit run (#424): an empty project, left for a new one.
      name: "exit",
      testMatch: /exit-run\.spec\.ts/,
      use: { baseURL: "http://127.0.0.1:8773" },
    },
  ],
  webServer: [
    serve("seeded", "8765", ""),
    serve("empty", "8766", "--empty"),
    serve("runs", "8767", "--unrun"),
    serve("walkthrough", "8768", "--empty"),
    serve("examples", "8769", "--empty"),
    serve("classification", "8770", "--empty"),
    serve("validation", "8771", "--empty"),
    serve("comparison", "8772", "--empty"),
    serve("exit", "8773", "--empty"),
  ],
});
