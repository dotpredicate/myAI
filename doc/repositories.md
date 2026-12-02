# Repositories

Repositories are sources of data shared with workspaces.

## Spec

- Display name and internal name (the key used in paths).
- Path - canonicalized, so symlinks do not create a second repository for the
  same directory.
- Type - a plain folder or a Git repository, detected when not stated.

One path is one repository: registering an existing folder again is refused.

## Access

There are no configurable security levels. The invariant is:

- repositories are mounted read-only for `bash`,
- `/workspace` is writable,
- changes go through `replace_file` or `apply_patch`,
- a change blocks the conversation until the user approves it; nothing is
  written before that.

Deleting a repository detaches it from every workspace and never touches files
on disk.

## Related

- [workspaces](workspaces.md) - what a repository serves.
- [environment](environment.md) - how the model reaches it.
