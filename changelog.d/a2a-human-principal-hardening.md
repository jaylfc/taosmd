### Fixed

- a2a human principal hardening: a human sender now needs a verified, short-lived assertion for this bus, in every mode.
- a2a human principal hardening: the task edge `created_by` field takes the same human check, assertion times get an explicit 60 second leeway, and lookalike `human:` ids are refused.
