# Configure paths for a local copy of a study template

Start with `expand` in [configure_paths.py](configure_paths.py). It replaces data, checkpoint and output placeholders in a [configuration template](../../templates/) with paths you supply, and writes a new JSON file. This utility supports setup across experiments. The original analysis scripts still check their recorded input and configuration hashes.

From the repository root, you can check the substitution using only the Python standard library.

```sh
python code/portable/configure_paths.py --self-test
```
