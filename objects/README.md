# Objects

Put files here that you want to hand to Conversation+ by name.

- Name a file in a message by its full name, extension and all: `@object.manual.txt`,
  or `@object.cars/cary.png` for a file in a folder. Case does not matter.
- Text files (`.txt`, `.md`, `.json`, `.csv`, code and the like) are read as text,
  pictures are shown to the model, and a video is shown as its first 20 seconds. PDFs
  are not read.
- A file is read once, for the reply to the message that names it. Later replies are
  told only that it was there.
- `@object.info.cars/cary.png` makes a picture's or a video's settings a macro for that
  conversation: the model can call it with a new prompt, another picture, or the
  prompt the file was made with, its wildcards drawn again. It is refused when the
  checkpoint or a LoRA it was made with is not here.
- `@object.wildcard.colors.txt` draws one line from the Wildcards folder's `colors.txt`,
  in its place.
- The model never sees a list of these files and cannot search them: only the files a
  message names are read.

Your files here are yours: the extension's updates never touch them. This README is
the only file of the extension's in this folder.

Forge's Settings → Model Chain: Objects chooses another folder, which kinds of file
may be read, and how much of the conversation's room one message's objects may take.
