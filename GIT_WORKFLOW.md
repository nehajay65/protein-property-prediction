# Git, as used on this project

You learn Git by using it daily on real work, not by studying it. This is the
subset that covers almost everything, in the order you will meet it.

## Once, at the start

```bash
git config --global user.name "Neha Jay Janapa Anilkumar"
git config --global user.email "your@email.com"
git config --global init.defaultBranch main
git config --global pull.rebase true
```

Create an empty repository on GitHub (no README, no .gitignore — this folder
already has them), then:

```bash
cd protein-property-prediction
git init
git add .
git commit -m "Initial scaffold: splits, evaluation, tests"
git remote add origin git@github.com:YOURNAME/protein-property-prediction.git
git push -u origin main
```

If SSH is not set up, use the HTTPS URL GitHub shows you and a personal access
token as the password.

## Every working session

```bash
git status                  # what have I changed?
git diff                    # show me exactly what changed
git add src/ppp/models.py   # stage specific files, not always "git add ."
git commit -m "Add learning curve helper"
git push
```

Commit when something works, not when everything is finished. Several small
commits a session is correct; one commit a week is not. A reviewer reading
your history should be able to follow your thinking.

## Writing commit messages

A good message says what changed and why, in the imperative:

```
Add similarity-aware k-fold splitting
Fix leakage report counting test sequences twice
Switch to Spearman as the headline metric for ranking tasks
```

Not `update`, `fix`, `stuff`, `asdf`.

## Branches, when trying something uncertain

```bash
git checkout -b try-finetuning     # new branch
# ... work, commit as usual ...
git checkout main                  # back to the safe version
git merge try-finetuning           # if it worked
git branch -D try-finetuning       # if it did not
```

Use a branch whenever you are about to do something you might want to undo.
This is what makes experiments cheap.

## When you break something

```bash
git diff                     # what did I change?
git restore src/ppp/data.py  # throw away uncommitted changes to one file
git log --oneline            # list recent commits
git show abc1234             # see exactly what one commit changed
git revert abc1234           # undo a commit by making a new one
```

`git revert` is safe and `git reset --hard` destroys work. Prefer revert.

## What never goes in the repository

Already handled by `.gitignore`, but know why:

- **Raw data** you do not have the right to redistribute. Record where it came
  from in `data/README.md` instead.
- **Embeddings and model checkpoints.** Large binaries make a repository
  painful to clone and Git handles them badly.
- **Credentials, API keys, `.env` files.** Once pushed, assume compromised.
- **`.ipynb_checkpoints`, `__pycache__`, `.DS_Store`.**

Notebooks are the awkward case: they store output in the file, so every run
creates a huge diff. Keep notebooks for exploration, move anything that
matters into `src/`, and clear outputs before committing.

## Making the repository worth reading

By the time you link this on your CV:

- README states the question in the first two sentences and shows the headline
  result above the fold.
- `git log --oneline` reads as a coherent story.
- A stranger can clone it and run the smoke test without asking you anything.
- No commented-out code, no `test2_final_v3.py`, no dead notebooks.
- The repository is pinned on your GitHub profile.

## The eight commands that are 95% of real use

`status` · `diff` · `add` · `commit` · `push` · `pull` · `log` · `checkout -b`

Everything else you can look up the three times a year you need it.
