### Added

- `taosmd.generator_profiles.select_catalog_model` takes a `tier3` argument, so a caller can say which models count as the top catalogue tier.

  WHY: the function already accepted a custom `preference` order, but tier membership always came from the built-in `CATALOG_TIER3_PREFERENCES`, so a custom list was only partly honoured.

### How to use

    from taosmd.generator_profiles import select_catalog_model

    select_catalog_model(["qwen3:4b"])                    # (2, "qwen3:4b")
    select_catalog_model(["qwen3:4b"], tier3=("qwen3",))  # (3, "qwen3:4b")

Names in `tier3` only have an effect when they are also in `preference`. Upper and lower case are treated the same.

### Upgrade notes

Nothing to do. The default is the built-in list, so existing callers and the nightly catalogue run pick the same models as before. This is a Python API argument only: there is no setting, CLI flag or HTTP route for it.
