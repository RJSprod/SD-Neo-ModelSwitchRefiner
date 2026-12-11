# Wildcards

Put your wildcard files in this folder: plain text files whose names end in `.txt`.

- One line is one choice. `__color__` in a prompt becomes one line of `color.txt`.
- Blank lines are skipped, and so is a line that starts with `#`.
- A file in a folder is named with its folder: `people/names.txt` is `__people/names__`.
- `__names__` also finds `names.txt` in any folder, and `*` stands for any part of a
  name: `__people/*__` draws from every file in `people`.
- A line can hold a wildcard of its own; it is drawn where the line goes.
- Each picture draws from its own seed, the way the Dynamic Prompts extension drew:
  the same prompt and seed pick the same line from the same file.
- A line is drawn once however many times it is written: repeating a line does not
  make it more likely.
- Only `__name__` is read. `{a|b}`, `${...}` and the rest of Dynamic Prompts' own
  syntax stay in the prompt as they are written.

Your files here are yours: the extension's updates never touch them. This README is
the only file of the extension's in this folder, and it is not a wildcard.

Forge's Settings → Model Chain: Wildcards has the manager: your files and a box to
edit each, Upload, Import from Dynamic Prompts, and Try, which shows what a seed would
draw.
