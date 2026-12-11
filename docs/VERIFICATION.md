# Verification

Checked on December 11, 2026 with Python 3.12.

## Automated tests

`python -m unittest -v`: **8 tests passed**.

## Run and interaction checks

- python model.py: regenerated and verified the saved artifact and metadata; 28 of 30 held-out examples were classified correctly.
- Live HTTP and JavaScript DOM checks: valid inference, malformed input, missing fields and the deliberate units-stress review path.
- Docker build and container smoke checks are automated in .github/workflows/docker.yml.

Interface interactions were checked with a JavaScript DOM runtime against the actual pages and running APIs. This checks controls and application logic; it does not establish native browser layout or rendering.
