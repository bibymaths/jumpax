# Security policy

## Supported versions

`jumpax` is a young research library. Security fixes go into the latest minor release line only.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | yes       |
| < 0.1   | no        |

## Reporting a vulnerability

Please do **not** open a public issue, discussion or pull request for a suspected vulnerability.

Report it privately through GitHub's private vulnerability reporting instead:

1. Go to the repository's [Security tab](https://github.com/bibymaths/jumpax/security).
2. Choose **Report a vulnerability**, or open the form at
   <https://github.com/bibymaths/jumpax/security/advisories/new> directly.
3. Describe the problem, the affected versions, and how to reproduce it. A minimal script or input file helps a lot.

Only the maintainer ([@bibymaths](https://github.com/bibymaths)) can see the report. You can expect:

- an acknowledgement within 7 days;
- an assessment and, if confirmed, a plan for a fix within 30 days;
- credit in the advisory and the changelog when the fix is released, unless you ask to stay anonymous.

## Scope

In scope are problems in the code published as the `jumpax` package on PyPI and in this repository, for example:

- loading untrusted files (checkpoints, `.npz`/CSV inputs) leading to code execution;
- the `jumpax` command-line interface writing outside the directory it was given;
- compromise of the release workflow or the published distributions.

Out of scope are vulnerabilities in third-party dependencies such as JAX, Equinox, Optax, NumPy or SciPy. Please
report those to the respective projects. Numerical inaccuracy or a model that trains badly is a bug, not a security
issue: open a regular [issue](https://github.com/bibymaths/jumpax/issues) for that.
