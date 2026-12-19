# Contributing

Contributions are welcome: bug reports, documentation fixes, new examples and
code changes alike.

- Read the [contributing guide](https://github.com/bibymaths/jumpax/blob/main/CONTRIBUTING.md)
  for the development setup, test commands and pull request checklist.
- Report bugs or suggest features in the
  [issue tracker](https://github.com/bibymaths/jumpax/issues).
- Please follow the
  [code of conduct](https://github.com/bibymaths/jumpax/blob/main/CODE_OF_CONDUCT.md)
  in all project spaces.

## Building these docs

The site is built with [Zensical](https://zensical.org). From the repository root:

```bash
pip install -e ".[all]" zensical mkdocstrings-python
zensical serve          # live preview at http://localhost:8000
zensical build --clean  # static site in site/
```

Pages live in `docs/`, the configuration in `zensical.toml`, and the theme
colours in `docs/stylesheets/jumpax.css`.
