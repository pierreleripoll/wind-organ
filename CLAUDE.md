# CLAUDE.md

How to install, play and check the engine is in [README.md](README.md) (see "Install" and
"Check a change").

## Worktrees

Every branch has its own git worktree, tmux session and agent. The session is
`wind-organ/<branch>` and its panes are `agent` and `shell`. There is no dev server
and no port.

- Each worktree has its own `.venv`, made at setup. Run `.venv/bin/python` from the
  worktree root, not the venv of the main checkout.
- Work on this branch only. Never push `main`. When the work is ready, say so, and
  a human runs `wtx land <branch>` from the main checkout.
- A pre-push hook enforces this. If it refuses a push, that is the design, not a bug
  to work around.
- Kill only the processes you started. A `pkill -f wind_organ` also stops what
  other worktrees are playing or rendering.

### Directories outside this repo

- `theremin` at `../theremin`, access `pair`. Read it as much as you like, with no
  prompt. Never write in it.
- To change it (for example, to add the `State` fields that a new `Params` field
  needs), ask for a paired worktree: a human runs
  `wtx go <branch> --with theremin=<branch>`, and the change lands through the
  theremin's own pull request.
- The theremin venv installs `../wind-organ` in editable mode. So the theremin runs
  the code of the main checkout, not the code of this worktree.
